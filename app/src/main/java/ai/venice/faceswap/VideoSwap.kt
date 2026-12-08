package ai.venice.faceswap

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.media.Image
import android.media.ImageReader
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileDescriptor
import java.nio.ByteBuffer
import kotlin.math.max

class VideoFaceSwapper(private val context: Context, private val engine: FaceEngine) {

    companion object {
        const val SEGMENT_US = 3L * 60L * 1_000_000L
        const val STATE_FILE = "state.txt"
    }

    class Meta(
        val durationUs: Long,
        val srcW: Int,
        val srcH: Int,
        val rotation: Int,
        val fps: Float,
        val audioFormat: MediaFormat?
    )

    @Volatile private var cancelled = false
    fun cancel() { cancelled = true }

    fun segmentCount(meta: Meta): Int =
        max(1, ((meta.durationUs + SEGMENT_US - 1) / SEGMENT_US).toInt())

    fun readMeta(input: Uri): Meta {
        val extractor = MediaExtractor()
        try {
            extractor.setDataSource(context, input, null)
            var videoTrack = -1
            var audioFormat: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val mime = extractor.getTrackFormat(i).getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("video/") && videoTrack < 0) videoTrack = i
                if (mime.startsWith("audio/")) audioFormat = extractor.getTrackFormat(i)
            }
            if (videoTrack < 0) throw IllegalStateException("That file has no video track")

            val f = extractor.getTrackFormat(videoTrack)
            val duration = try { f.getLong(MediaFormat.KEY_DURATION) } catch (_: Throwable) { 0L }
            val fps = try { f.getFloat(MediaFormat.KEY_FRAME_RATE) } catch (_: Throwable) { 30f }
            val rotation = try { f.getInteger(MediaFormat.KEY_ROTATION) } catch (_: Throwable) { 0 }

            return Meta(
                durationUs = duration,
                srcW = f.getInteger(MediaFormat.KEY_WIDTH),
                srcH = f.getInteger(MediaFormat.KEY_HEIGHT),
                rotation = rotation,
                fps = if (fps > 1f) fps else 30f,
                audioFormat = audioFormat
            )
        } finally {
            extractor.release()
        }
    }

    suspend fun buildSegments(
        input: Uri,
        jobDir: File,
        meta: Meta,
        stride: Int,
        maxWidth: Int,
        swapAll: Boolean,
        colorMatch: Boolean,
        onProgress: (Long, Long) -> Unit
    ) = withContext(Dispatchers.Default) {
        val total = segmentCount(meta)
        val stateFile = File(jobDir, STATE_FILE)
        var startIndex = 0
        var doneFrames = 0L

        if (stateFile.exists()) {
            val parts = stateFile.readText().trim().split(":")
            if (parts.size == 2) {
                startIndex = parts[0].toIntOrNull() ?: 0
                doneFrames = parts[1].toLongOrNull() ?: 0L
            }
        }

        val rawW = if (meta.srcW > maxWidth) maxWidth else meta.srcW
        val outW = (rawW / 2) * 2
        val outH = ((meta.srcH.toLong() * outW / meta.srcW).toInt() / 2) * 2
        val scale = outW.toFloat() / meta.srcW

        for (seg in startIndex until total) {
            if (cancelled) throw kotlinx.coroutines.CancellationException("Cancelled")

            val segStart = seg * SEGMENT_US
            val segLen = minOf(SEGMENT_US, meta.durationUs - segStart)
            if (segLen <= 0L) break

            val segFile = File(jobDir, "seg_%04d.mp4".format(seg))
            segFile.delete()

            val produced = processSegment(
                input, segFile, segStart, segLen, meta, outW, outH, scale,
                stride, swapAll, colorMatch
            ) { frames, pts ->
                onProgress(doneFrames + frames, pts)
            }

            doneFrames += produced
            stateFile.writeText("${seg + 1}:$doneFrames")
        }
    }

    private suspend fun processSegment(
        input: Uri,
        segFile: File,
        segStartUs: Long,
        segLenUs: Long,
        meta: Meta,
        outW: Int,
        outH: Int,
        scale: Float,
        stride: Int,
        swapAll: Boolean,
        colorMatch: Boolean,
        onFrame: (Long, Long) -> Unit
    ): Long = withContext(Dispatchers.Default) {

        val extractor = MediaExtractor()
        var decoder: MediaCodec? = null
        var encoder: MediaCodec? = null
        var reader: ImageReader? = null
        var muxer: MediaMuxer? = null
        var muxerStarted = false
        var work: Bitmap? = null
        var frames = 0L

        try {
            extractor.setDataSource(context, input, null)
            var videoTrack = -1
            for (i in 0 until extractor.trackCount) {
                val mime = extractor.getTrackFormat(i).getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("video/")) { videoTrack = i; break }
            }
            if (videoTrack < 0) throw IllegalStateException("That file has no video track")

            val vFormat = extractor.getTrackFormat(videoTrack)
            val mime = vFormat.getString(MediaFormat.KEY_MIME)!!
            extractor.selectTrack(videoTrack)
            extractor.seekTo(segStartUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)

            val readerLocal = try {
                ImageReader.newInstance(meta.srcW, meta.srcH, ImageFormat.YUV_420_888, 3)
            } catch (e: Throwable) {
                ImageReader.newInstance(meta.srcW, meta.srcH, ImageFormat.PRIVATE, 3)
            }
            reader = readerLocal

            val dec = MediaCodec.createDecoderByType(mime)
            dec.configure(vFormat, readerLocal.surface, null, 0)
            dec.start()
            decoder = dec

            val encFormat = MediaFormat.createVideoFormat("video/avc", outW, outH).apply {
                setInteger(
                    MediaFormat.KEY_COLOR_FORMAT,
                    MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
                )
                setInteger(MediaFormat.KEY_BIT_RATE, (outW.toLong() * outH * 5).toInt())
                setInteger(MediaFormat.KEY_FRAME_RATE, (meta.fps / stride).toInt().coerceAtLeast(8))
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            }
            val enc = MediaCodec.createEncoderByType("video/avc")
            enc.configure(encFormat, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            enc.start()
            encoder = enc

            val mux = MediaMuxer(segFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            muxer = mux

            val info = MediaCodec.BufferInfo()
            var videoMuxTrack = -1
            var inputDone = false
            var encoderDone = false
            var seen = 0L
            val segEndUs = segStartUs + segLenUs

            suspend fun drainEncoder(eos: Boolean) {
                while (true) {
                    val index = enc.dequeueOutputBuffer(info, if (eos) 10_000 else 0)
                    if (index == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                        videoMuxTrack = mux.addTrack(enc.outputFormat)
                        mux.start()
                        muxerStarted = true
                    } else if (index >= 0) {
                        if (info.size > 0 && muxerStarted) {
                            val buffer = enc.getOutputBuffer(index)!!
                            buffer.position(info.offset)
                            buffer.limit(info.offset + info.size)
                            mux.writeSampleData(videoMuxTrack, buffer, info)
                        }
                        enc.releaseOutputBuffer(index, false)
                        if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
                            encoderDone = true
                            return
                        }
                    } else {
                        return
                    }
                }
            }

            suspend fun encodeFrame(bitmap: Bitmap, pts: Long) {
                var queued = false
                while (!queued) {
                    val index = enc.dequeueInputBuffer(10_000)
                    if (index >= 0) {
                        val image = enc.getInputImage(index)!!
                        bitmapToYuv(bitmap, image)
                        val buffer = enc.getInputBuffer(index)!!
                        enc.queueInputBuffer(index, 0, buffer.capacity(), pts, 0)
                        queued = true
                    }
                    drainEncoder(false)
                }
            }

            while (!encoderDone) {
                if (cancelled) throw kotlinx.coroutines.CancellationException("Cancelled")

                if (!inputDone) {
                    val index = dec.dequeueInputBuffer(10_000)
                    if (index >= 0) {
                        val buffer = dec.getInputBuffer(index)!!
                        val size = extractor.readSampleData(buffer, 0)
                        if (size < 0) {
                            dec.queueInputBuffer(index, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            dec.queueInputBuffer(index, 0, size, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }

                val outIndex = dec.dequeueOutputBuffer(info, 10_000)
                if (outIndex >= 0) {
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
                        dec.releaseOutputBuffer(outIndex, false)
                        val eosIndex = enc.dequeueInputBuffer(10_000)
                        if (eosIndex >= 0) {
                            enc.queueInputBuffer(
                                eosIndex, 0, 0, info.presentationTimeUs,
                                MediaCodec.BUFFER_FLAG_END_OF_STREAM
                            )
                        }
                        drainEncoder(true)
                    } else {
                        val pts = info.presentationTimeUs
                        dec.releaseOutputBuffer(outIndex, true)

                        if (pts >= segEndUs) {
                            val eosIndex = enc.dequeueInputBuffer(10_000)
                            if (eosIndex >= 0) {
                                enc.queueInputBuffer(eosIndex, 0, 0, pts, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            }
                            drainEncoder(true)
                            continue
                        }

                        val image = readerLocal.acquireLatestImage()
                        if (image != null) {
                            try {
                                val keep = seen % stride == 0L
                                seen++
                                if (keep) {
                                    val frame = if (work == null || work!!.width != image.width) {
                                        work?.recycle()
                                        Bitmap.createBitmap(image.width, image.height, Bitmap.Config.ARGB_8888)
                                            .also { work = it }
                                    } else {
                                        work!!
                                    }
                                    yuvToBitmap(image, frame)

                                    val scaled = if (scale != 1f) {
                                        Bitmap.createScaledBitmap(frame, outW, outH, true)
                                    } else {
                                        frame
                                    }
                                    val processed = engine.processFrame(scaled, swapAll, colorMatch)
                                    frames++
                                    if (frames <= 3) dumpDebug(processed, frames)
                                    encodeFrame(processed, (pts - segStartUs).coerceAtLeast(0L))
                                    onFrame(frames, pts)

                                    if (processed !== frame) processed.recycle()
                                    if (scaled !== frame) scaled.recycle()
                                }
                            } finally {
                                image.close()
                            }
                        }
                    }
                }
            }
        } finally {
            try { if (muxerStarted) muxer?.stop() } catch (_: Throwable) {}
            try { muxer?.release() } catch (_: Throwable) {}
            try { decoder?.stop(); decoder?.release() } catch (_: Throwable) {}
            try { encoder?.stop(); encoder?.release() } catch (_: Throwable) {}
            try { reader?.close() } catch (_: Throwable) {}
            try { extractor.release() } catch (_: Throwable) {}
            work?.recycle()
        }
        frames
    }

    suspend fun concat(
        input: Uri,
        jobDir: File,
        outFd: FileDescriptor,
        meta: Meta,
        segCount: Int
    ) = withContext(Dispatchers.Default) {

        val muxer = MediaMuxer(outFd, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        var started = false
        var videoTrack = -1
        val audioTrack = meta.audioFormat?.let { muxer.addTrack(it) } ?: -1

        try {
            if (meta.rotation != 0) muxer.setOrientationHint(meta.rotation)

            var offset = 0L
            val buffer = ByteBuffer.allocateDirect(2 * 1024 * 1024)
            val info = MediaCodec.BufferInfo()

            for (seg in 0 until segCount) {
                val segFile = File(jobDir, "seg_%04d.mp4".format(seg))
                if (!segFile.exists()) continue

                val ex = MediaExtractor()
                try {
                    ex.setDataSource(segFile.absolutePath)
                    var track = -1
                    for (i in 0 until ex.trackCount) {
                        val mime = ex.getTrackFormat(i).getString(MediaFormat.KEY_MIME) ?: continue
                        if (mime.startsWith("video/")) { track = i; break }
                    }
                    if (track < 0) continue

                    ex.selectTrack(track)
                    if (videoTrack < 0) {
                        videoTrack = muxer.addTrack(ex.getTrackFormat(track))
                        muxer.start()
                        started = true
                    }

                    while (true) {
                        val size = ex.readSampleData(buffer, 0)
                        if (size < 0) break
                        info.set(0, size, ex.sampleTime + offset, ex.sampleFlags)
                        muxer.writeSampleData(videoTrack, buffer, info)
                        ex.advance()
                    }
                } finally {
                    ex.release()
                }
                offset += SEGMENT_US
            }

            if (!started) throw IllegalStateException("No segments were produced")

            if (audioTrack >= 0) {
                val ex = MediaExtractor()
                try {
                    ex.setDataSource(context, input, null)
                    var aTrack = -1
                    for (i in 0 until ex.trackCount) {
                        val mime = ex.getTrackFormat(i).getString(MediaFormat.KEY_MIME) ?: continue
                        if (mime.startsWith("audio/")) { aTrack = i; break }
                    }
                    if (aTrack >= 0) {
                        ex.selectTrack(aTrack)
                        val abuf = ByteBuffer.allocateDirect(512 * 1024)
                        while (true) {
                            val size = ex.readSampleData(abuf, 0)
                            if (size < 0) break
                            info.set(0, size, ex.sampleTime, ex.sampleFlags)
                            muxer.writeSampleData(audioTrack, abuf, info)
                            ex.advance()
                        }
                    }
                } finally {
                    ex.release()
                }
            }
        } finally {
            try { if (started) muxer.stop() } catch (_: Throwable) {}
            try { muxer.release() } catch (_: Throwable) {}
        }
    }

    private fun dumpDebug(bitmap: Bitmap, index: Long) {
        try {
            val values = android.content.ContentValues().apply {
                put(android.provider.MediaStore.Images.Media.DISPLAY_NAME, "debug_$index.jpg")
                put(android.provider.MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                put(
                    android.provider.MediaStore.Images.Media.RELATIVE_PATH,
                    android.os.Environment.DIRECTORY_PICTURES + "/FaceSwap"
                )
            }
            val uri = context.contentResolver.insert(
                android.provider.MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values
            ) ?: return
            context.contentResolver.openOutputStream(uri)?.use {
                bitmap.compress(Bitmap.CompressFormat.JPEG, 90, it)
            }
        } catch (_: Throwable) {
        }
    }

    private fun yuvToBitmap(image: Image, out: Bitmap) {
        val width = image.width
        val height = image.height
        if (image.planes.size < 3) return

        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer
        val pixels = IntArray(width * height)

        for (row in 0 until height) {
            val yRow = row * yPlane.rowStride
            val uvRow = row / 2
            for (col in 0 until width) {
                val y = yBuf.get(yRow + col * yPlane.pixelStride).toInt() and 0xFF
                val uvCol = (col / 2) * uPlane.pixelStride
                val u = (uBuf.get(uvRow * uPlane.rowStride + uvCol).toInt() and 0xFF) - 128
                val v = (vBuf.get(uvRow * vPlane.rowStride + uvCol).toInt() and 0xFF) - 128

                val y1 = (y - 16).coerceAtLeast(0)
                var r = (1.164f * y1 + 1.596f * v).toInt()
                var g = (1.164f * y1 - 0.392f * u - 0.813f * v).toInt()
                var b = (1.164f * y1 + 2.017f * u).toInt()
                r = r.coerceIn(0, 255); g = g.coerceIn(0, 255); b = b.coerceIn(0, 255)

                pixels[row * width + col] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        out.setPixels(pixels, 0, width, 0, 0, width, height)
    }

    private fun bitmapToYuv(bitmap: Bitmap, image: Image) {
        val width = image.width
        val height = image.height
        if (image.planes.size < 3) return

        val pixels = IntArray(width * height)
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height)

        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        for (row in 0 until height) {
            val yRow = row * yPlane.rowStride
            for (col in 0 until width) {
                val c = pixels[row * width + col]
                val r = (c shr 16) and 0xFF
                val g = (c shr 8) and 0xFF
                val b = c and 0xFF

                val y = ((77 * r + 150 * g + 29 * b + 128) shr 8) + 16
                yPlane.buffer.put(yRow + col * yPlane.pixelStride, y.coerceIn(0, 255).toByte())

                if (row % 2 == 0 && col % 2 == 0) {
                    val uvIndex = (row / 2) * uPlane.rowStride + (col / 2) * uPlane.pixelStride
                    val u = ((-43 * r - 85 * g + 128 * b + 128) shr 8) + 128
                    val v = ((128 * r - 107 * g - 21 * b + 128) shr 8) + 128
                    uPlane.buffer.put(uvIndex, u.coerceIn(0, 255).toByte())
                    vPlane.buffer.put(
                        (row / 2) * vPlane.rowStride + (col / 2) * vPlane.pixelStride,
                        v.coerceIn(0, 255).toByte()
                    )
                }
            }
        }
    }
}

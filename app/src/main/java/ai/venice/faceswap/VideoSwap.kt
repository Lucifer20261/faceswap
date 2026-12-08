package ai.venice.faceswap

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.media.Image
import android.media.ImageReader
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import android.graphics.ImageFormat
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer

class VideoFaceSwapper(private val context: Context, private val engine: FaceEngine) {

    @Volatile private var cancelled = false
    fun cancel() { cancelled = true }

    suspend fun process(
        input: Uri,
        output: File,
        maxWidth: Int,
        swapAll: Boolean,
        colorMatch: Boolean,
        onProgress: (Float, Long) -> Unit
    ) = withContext(Dispatchers.Default) {

        val extractor = MediaExtractor()
        var decoder: MediaCodec? = null
        var encoder: MediaCodec? = null
        var reader: ImageReader? = null
        var muxer: MediaMuxer? = null
        var muxerStarted = false
        var work: Bitmap? = null

        try {
            extractor.setDataSource(context, input, null)

            var videoTrack = -1
            var audioTrack = -1
            for (i in 0 until extractor.trackCount) {
                val mime = extractor.getTrackFormat(i).getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("video/") && videoTrack < 0) videoTrack = i
                if (mime.startsWith("audio/") && audioTrack < 0) audioTrack = i
            }
            if (videoTrack < 0) throw IllegalStateException("That file has no video track")

            val vFormat = extractor.getTrackFormat(videoTrack)
            val mime = vFormat.getString(MediaFormat.KEY_MIME)!!
            val srcW = vFormat.getInteger(MediaFormat.KEY_WIDTH)
            val srcH = vFormat.getInteger(MediaFormat.KEY_HEIGHT)
            val rotation = try { vFormat.getInteger(MediaFormat.KEY_ROTATION) } catch (_: Throwable) { 0 }
            val durationUs = try { vFormat.getLong(MediaFormat.KEY_DURATION) } catch (_: Throwable) { 0L }

            val outW = if (srcW > maxWidth) ((maxWidth / 2) * 2) else srcW
            val outH = ((srcH.toLong() * outW / srcW).toInt() / 2) * 2
            val scale = outW.toFloat() / srcW

            val readerLocal = ImageReader.newInstance(srcW, srcH, ImageFormat.PRIVATE, 3)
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
                setInteger(MediaFormat.KEY_BIT_RATE, (outW.toLong() * outH * 6).toInt())
                setInteger(MediaFormat.KEY_FRAME_RATE, 30)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            }
            val enc = MediaCodec.createEncoderByType("video/avc")
            enc.configure(encFormat, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            enc.start()
            encoder = enc

            val mux = MediaMuxer(output.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            muxer = mux
            if (rotation != 0) mux.setOrientationHint(rotation)

            var audioMuxTrack = -1
            if (audioTrack >= 0) {
                audioMuxTrack = mux.addTrack(extractor.getTrackFormat(audioTrack))
            }

            val info = MediaCodec.BufferInfo()
            var videoMuxTrack = -1
            var inputDone = false
            var encoderDone = false
            var frameIndex = 0L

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
                            enc.queueInputBuffer(eosIndex, 0, 0, info.presentationTimeUs, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                        }
                        drainEncoder(true)
                    } else {
                        dec.releaseOutputBuffer(outIndex, true)
                        val image = readerLocal.acquireLatestImage()
                        if (image != null) {
                            try {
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
                                encodeFrame(processed, info.presentationTimeUs)

                                if (processed !== frame) processed.recycle()
                                if (scaled !== frame) scaled.recycle()

                                frameIndex++
                                if (durationUs > 0) {
                                    onProgress(
                                        (info.presentationTimeUs.toFloat() / durationUs).coerceIn(0f, 1f),
                                        frameIndex
                                    )
                                }
                            } finally {
                                image.close()
                            }
                        }
                    }
                }
            }

            if (!muxerStarted) throw IllegalStateException("Encoder produced no frames")

            if (audioMuxTrack >= 0) {
                extractor.selectTrack(audioTrack)
                val buffer = ByteBuffer.allocateDirect(512 * 1024)
                while (true) {
                    val size = extractor.readSampleData(buffer, 0)
                    if (size < 0) break
                    val aInfo = MediaCodec.BufferInfo()
                    aInfo.set(0, size, extractor.sampleTime, extractor.sampleFlags)
                    mux.writeSampleData(audioMuxTrack, buffer, aInfo)
                    extractor.advance()
                }
            }

            mux.stop()
            muxerStarted = false
        } finally {
            try { if (muxerStarted) muxer?.stop() } catch (_: Throwable) {}
            try { muxer?.release() } catch (_: Throwable) {}
            try { decoder?.stop(); decoder?.release() } catch (_: Throwable) {}
            try { encoder?.stop(); encoder?.release() } catch (_: Throwable) {}
            try { reader?.close() } catch (_: Throwable) {}
            try { extractor.release() } catch (_: Throwable) {}
            work?.recycle()
        }
    }

    private fun yuvToBitmap(image: Image, out: Bitmap) {
        val width = image.width
        val height = image.height
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer
        val pixels = IntArray(width * height)

        for (row in 0 until height) {
            val yRow = row * yPlane.rowStride
            val uvRow = (row / 2)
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
                    vPlane.buffer.put((row / 2) * vPlane.rowStride + (col / 2) * vPlane.pixelStride, v.coerceIn(0, 255).toByte())
                }
            }
        }
    }
}

object GallerySaver {
    fun save(context: Context, file: File): Uri {
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, "faceswap_${System.currentTimeMillis()}.mp4")
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/FaceSwap")
            put(MediaStore.Video.Media.IS_PENDING, 1)
        }
        val resolver = context.contentResolver
        val uri = resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
            ?: throw IllegalStateException("Could not create the output file")

        resolver.openOutputStream(uri)?.use { out ->
            file.inputStream().use { it.copyTo(out) }
        } ?: throw IllegalStateException("Could not write the output file")

        values.clear()
        values.put(MediaStore.Video.Media.IS_PENDING, 0)
        resolver.update(uri, values, null, null)
        return uri
    }
}

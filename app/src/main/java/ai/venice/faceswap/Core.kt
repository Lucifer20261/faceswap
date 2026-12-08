package ai.venice.faceswap

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.RadialGradient
import android.graphics.Shader
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.tasks.await
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

object Models {
    const val INSWAPPER = "inswapper_128.onnx"
    const val ARCFACE = "arcface_w600k_r50.onnx"
    const val EMAP = "emap.bin"

    private const val MIN_INSWAPPER = 200L * 1024 * 1024
    private const val MIN_ARCFACE = 40L * 1024 * 1024

    fun minSize(name: String) = if (name == INSWAPPER) MIN_INSWAPPER else MIN_ARCFACE

    val sources: Map<String, List<String>> = mapOf(
        INSWAPPER to listOf(
            "https://huggingface.co/deepinsight/inswapper/resolve/main/inswapper_128.onnx",
            "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
            "https://huggingface.co/ModelsLab/inswapper/resolve/main/inswapper_128.onnx"
        ),
        ARCFACE to listOf(
            "https://huggingface.co/facefusion/models-3.0.0/resolve/main/arcface_w600k_r50.onnx",
            "https://huggingface.co/JackCui/facefusion/resolve/main/arcface_w600k_r50.onnx"
        )
    )
}

class ModelManager(private val dir: File) {

    fun file(name: String) = File(dir, name)

    fun isReady(): Boolean =
        file(Models.INSWAPPER).length() > Models.minSize(Models.INSWAPPER) &&
            file(Models.ARCFACE).length() > Models.minSize(Models.ARCFACE) &&
            file(Models.EMAP).length() == (512L * 512L * 4L)

    suspend fun ensureAll(onProgress: (String, Float) -> Unit) = withContext(Dispatchers.IO) {
        dir.mkdirs()
        for (name in listOf(Models.INSWAPPER, Models.ARCFACE)) {
            val target = file(name)
            if (target.length() <= Models.minSize(name)) download(name, target, onProgress)
        }
        if (!file(Models.EMAP).exists()) {
            EmapExtractor.extract(file(Models.INSWAPPER), file(Models.EMAP))
        }
    }

    private fun download(name: String, target: File, onProgress: (String, Float) -> Unit) {
        var lastError: Exception? = null
        for (url in Models.sources.getValue(name)) {
            try {
                val existing = if (target.exists()) target.length() else 0L
                val conn = (URL(url).openConnection() as HttpURLConnection).apply {
                    instanceFollowRedirects = true
                    connectTimeout = 20_000
                    readTimeout = 30_000
                    setRequestProperty("User-Agent", "FaceSwap-Android/1.0")
                    if (existing > 0) setRequestProperty("Range", "bytes=$existing-")
                }
                val code = conn.responseCode
                if (code !in 200..299) { conn.disconnect(); continue }

                val resume = existing > 0 && code == 206
                val total = conn.contentLengthLong + if (resume) existing else 0L
                var written = if (resume) existing else 0L

                conn.inputStream.use { input ->
                    FileOutputStream(target, resume).use { out ->
                        val buf = ByteArray(256 * 1024)
                        while (true) {
                            val n = input.read(buf)
                            if (n <= 0) break
                            out.write(buf, 0, n)
                            written += n
                            if (total > 0) onProgress(name, written.toFloat() / total)
                        }
                    }
                }
                conn.disconnect()
                if (target.length() > Models.minSize(name)) return
            } catch (e: Exception) {
                lastError = e
            }
        }
        throw lastError ?: IllegalStateException("Could not download $name")
    }
}

object EmapExtractor {
    private const val SIDE = 512

    fun extract(onnx: File, out: File) {
        RandomAccessFile(onnx, "r").use { raf ->
            val end = raf.length()
            val graph = findLengthDelimited(raf, 0L, end, 7)
                ?: throw IllegalStateException("Model file is not a valid ONNX graph")
            val floats = scanInitializers(raf, graph.first, graph.second)
                ?: throw IllegalStateException("emap matrix missing from model file")
            val bb = ByteBuffer.allocate(floats.size * 4).order(ByteOrder.LITTLE_ENDIAN)
            for (f in floats) bb.putFloat(f)
            out.writeBytes(bb.array())
        }
    }

    private fun readVarint(raf: RandomAccessFile): Long {
        var shift = 0
        var result = 0L
        while (true) {
            val b = raf.read()
            if (b < 0) throw IllegalStateException("Unexpected end of model file")
            result = result or ((b.toLong() and 0x7F) shl shift)
            if (b and 0x80 == 0) return result
            shift += 7
            if (shift > 63) throw IllegalStateException("Malformed varint")
        }
    }

    private fun skip(raf: RandomAccessFile, wire: Int) {
        when (wire) {
            0 -> readVarint(raf)
            1 -> raf.seek(raf.filePointer + 8)
            2 -> { val len = readVarint(raf); raf.seek(raf.filePointer + len) }
            5 -> raf.seek(raf.filePointer + 4)
            else -> throw IllegalStateException("Unsupported wire type $wire")
        }
    }

    private fun findLengthDelimited(raf: RandomAccessFile, from: Long, to: Long, field: Int): Pair<Long, Long>? {
        raf.seek(from)
        while (raf.filePointer < to) {
            val tag = readVarint(raf)
            val f = (tag ushr 3).toInt()
            val wire = (tag and 7).toInt()
            if (f == field && wire == 2) {
                val len = readVarint(raf)
                return raf.filePointer to len
            }
            skip(raf, wire)
        }
        return null
    }

    private fun scanInitializers(raf: RandomAccessFile, from: Long, len: Long): FloatArray? {
        val end = from + len
        raf.seek(from)
        var last: FloatArray? = null
        while (raf.filePointer < end) {
            val tag = readVarint(raf)
            val f = (tag ushr 3).toInt()
            val wire = (tag and 7).toInt()
            if (f == 5 && wire == 2) {
                val tLen = readVarint(raf)
                val start = raf.filePointer
                val parsed = parseTensor(raf, start, tLen)
                if (parsed != null) last = parsed
                raf.seek(start + tLen)
            } else {
                skip(raf, wire)
            }
        }
        return last
    }

    private fun parseTensor(raf: RandomAccessFile, from: Long, len: Long): FloatArray? {
        val end = from + len
        raf.seek(from)
        val dims = ArrayList<Long>(2)
        var dtype = -1L
        var dataOff = -1L
        var dataLen = 0L

        while (raf.filePointer < end) {
            val tag = readVarint(raf)
            val f = (tag ushr 3).toInt()
            val wire = (tag and 7).toInt()
            if (f == 1 && wire == 0) {
                dims.add(readVarint(raf))
            } else if (f == 1 && wire == 2) {
                val packedEnd = raf.filePointer + readVarint(raf)
                while (raf.filePointer < packedEnd) dims.add(readVarint(raf))
            } else if (f == 2 && wire == 0) {
                dtype = readVarint(raf)
            } else if ((f == 4 || f == 9) && wire == 2) {
                val dl = readVarint(raf)
                if (dims.size == 2 && dims[0] == SIDE.toLong() && dims[1] == SIDE.toLong() && dtype == 1L) {
                    dataOff = raf.filePointer
                    dataLen = dl
                }
                raf.seek(raf.filePointer + dl)
            } else {
                skip(raf, wire)
            }
        }

        if (dataOff < 0L || dataLen < (SIDE * SIDE * 4).toLong()) return null
        val bytes = ByteArray(SIDE * SIDE * 4)
        raf.seek(dataOff)
        raf.readFully(bytes)
        val arr = FloatArray(SIDE * SIDE)
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(arr)
        if (arr.all { it == 0f }) return null
        return arr
    }
}

object Align {
    val TEMPLATE_112 = floatArrayOf(
        38.2946f, 51.6963f,
        73.5318f, 51.5014f,
        56.0252f, 71.7366f,
        41.5493f, 92.3655f,
        70.7299f, 92.2041f
    )

    val TEMPLATE_128: FloatArray = FloatArray(TEMPLATE_112.size) { TEMPLATE_112[it] * (128f / 112f) }

    fun similarity(src: FloatArray, dst: FloatArray): Matrix? {
        val sdx = src[2] - src[0]
        val sdy = src[3] - src[1]
        val ddx = dst[2] - dst[0]
        val ddy = dst[3] - dst[1]
        val sLen = hypot(sdx, sdy)
        val dLen = hypot(ddx, ddy)
        if (sLen < 1e-3f || dLen < 1e-3f) return null

        val scale = dLen / sLen
        val theta = atan2(ddy, ddx) - atan2(sdy, sdx)
        val a = cos(theta) * scale
        val b = -sin(theta) * scale
        val c = sin(theta) * scale
        val d = cos(theta) * scale

        var scx = 0f
        var scy = 0f
        var dcx = 0f
        var dcy = 0f
        for (i in 0 until 5) {
            scx += src[2 * i]
            scy += src[2 * i + 1]
            dcx += dst[2 * i]
            dcy += dst[2 * i + 1]
        }
        scx /= 5f
        scy /= 5f
        dcx /= 5f
        dcy /= 5f

        val tx = dcx - (a * scx + b * scy)
        val ty = dcy - (c * scx + d * scy)

        return Matrix().apply {
            setValues(floatArrayOf(a, b, tx, c, d, ty, 0f, 0f, 1f))
        }
    }

    fun crop(source: Bitmap, kps: FloatArray, template: FloatArray, size: Int): Bitmap? {
        val m = similarity(kps, template) ?: return null
        val out = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        Canvas(out).drawBitmap(source, m, Paint(Paint.FILTER_BITMAP_FLAG))
        return out
    }
}

class FaceEngine(private val modelsDir: File) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val options = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(4)
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
    }

    private lateinit var swapper: OrtSession
    private lateinit var recognizer: OrtSession
    private lateinit var emap: FloatArray

    private var sourceInput = ""
    private var targetInput = ""
    private var sourceIsImage = false

    private var sourceData: FloatArray? = null
    private var sourceDims: LongArray = longArrayOf(1, 512)

    private val paint = Paint(Paint.FILTER_BITMAP_FLAG).apply { isAntiAlias = true }

    private val fastDetector: FaceDetector = FaceDetection.getClient(
        FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setMinFaceSize(0.05f)
            .build()
    )

    private val accurateDetector: FaceDetector = FaceDetection.getClient(
        FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setMinFaceSize(0.04f)
            .build()
    )

    private val mask: Bitmap by lazy {
        val b = Bitmap.createBitmap(128, 128, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(b)
        canvas.scale(1f, 1.16f, 64f, 64f)
        val p = Paint()
        p.shader = RadialGradient(
            64f, 64f, 56f,
            intArrayOf(0xFF000000.toInt(), 0xFF000000.toInt(), 0x00000000),
            floatArrayOf(0f, 0.74f, 1f),
            Shader.TileMode.CLAMP
        )
        canvas.drawRect(0f, 0f, 128f, 128f, p)
        b
    }

    fun load() {
        swapper = env.createSession(File(modelsDir, Models.INSWAPPER).absolutePath, options)
        recognizer = env.createSession(File(modelsDir, Models.ARCFACE).absolutePath, options)
        emap = readEmap(File(modelsDir, Models.EMAP))
        resolveInputs()
    }

    private fun readEmap(file: File): FloatArray {
        val bytes = file.readBytes()
        require(bytes.size == 512 * 512 * 4) { "emap.bin is corrupt" }
        val arr = FloatArray(512 * 512)
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(arr)
        return arr
    }

    private fun resolveInputs() {
        val names = swapper.inputNames.toList()
        var foundSource: String? = names.firstOrNull { it.contains("source", true) || it.contains("latent", true) }
        var foundTarget: String? = names.firstOrNull { it.contains("target", true) || it.contains("image", true) }

        if (foundSource == null || foundTarget == null) {
            try {
                for ((name, node) in swapper.inputInfo) {
                    val shape = (node.info as? TensorInfo)?.shape
                    val last = shape?.lastOrNull() ?: 0L
                    if (last == 512L || last == 112L) {
                        foundSource = name
                    } else if (last == 128L) {
                        foundTarget = name
                    }
                }
            } catch (_: Throwable) {
            }
        }

        val src: String = foundSource ?: names.getOrNull(0) ?: error("Swapper has no inputs")
        val tgt: String = foundTarget ?: names.getOrNull(1) ?: src
        sourceInput = src
        targetInput = tgt

        var lastDim = 0L
        try {
            val shape = (swapper.inputInfo[src]?.info as? TensorInfo)?.shape
            if (shape != null) lastDim = shape.lastOrNull() ?: 0L
        } catch (_: Throwable) {
        }
        sourceIsImage = lastDim == 112L || lastDim == 128L
        sourceDims = if (sourceIsImage) longArrayOf(1, 3, 112, 112) else longArrayOf(1, 512)
    }

    suspend fun prepareSource(bitmap: Bitmap) {
        val faces = detect(bitmap, true)
        val face = faces.maxByOrNull { it.boundingBox.width().toLong() * it.boundingBox.height() }
            ?: throw IllegalStateException("No face found in that photo. Use a sharp, front-facing portrait.")

        val kps = keypoints(face)
            ?: throw IllegalStateException("Could not read the face landmarks. Try another photo.")

        val crop = Align.crop(bitmap, kps, Align.TEMPLATE_112, 112)
            ?: throw IllegalStateException("Could not align the face. Try another photo.")

        if (sourceIsImage) {
            sourceData = toBlob(crop, 112, 1f / 127.5f, -1f)
        } else {
            val embedding = embed(crop)
            val projected = FloatArray(512)
            for (i in 0 until 512) {
                var sum = 0f
                val row = i * 512
                for (j in 0 until 512) sum += embedding[j] * emap[row + j]
                projected[i] = sum
            }
            sourceData = normalize(projected)
        }
        crop.recycle()
    }

    private fun embed(crop: Bitmap): FloatArray {
        val blob = toBlob(crop, 112, 1f / 127.5f, -1f)
        val name = recognizer.inputNames.first()
        OnnxTensor.createTensor(env, FloatBuffer.wrap(blob), longArrayOf(1, 3, 112, 112)).use { input ->
            recognizer.run(mapOf(name to input)).use { result ->
                val tensor = result.get(0) as OnnxTensor
                val out = FloatArray(512)
                tensor.floatBuffer.get(out)
                return normalize(out)
            }
        }
    }

    private fun normalize(v: FloatArray): FloatArray {
        var sum = 0f
        for (x in v) sum += x * x
        val norm = kotlin.math.sqrt(sum).coerceAtLeast(1e-6f)
        for (i in v.indices) v[i] /= norm
        return v
    }

    suspend fun processFrame(source: Bitmap, swapAll: Boolean, colorMatch: Boolean): Bitmap {
        val frame = source.copy(Bitmap.Config.ARGB_8888, true) ?: source
        val faces = detect(frame, false)
        if (faces.isEmpty()) return frame

        val chosen = if (swapAll) {
            faces
        } else {
            listOfNotNull(faces.maxByOrNull { it.boundingBox.width().toLong() * it.boundingBox.height() })
        }

        val canvas = Canvas(frame)
        val minPx = frame.width * 0.045f

        for (face in chosen) {
            if (face.boundingBox.width() < minPx) continue
            val kps = keypoints(face) ?: continue
            val m = Align.similarity(kps, Align.TEMPLATE_128) ?: continue
            val crop = Align.crop(frame, kps, Align.TEMPLATE_128, 128) ?: continue

            val swapped = swap(crop)
            if (swapped == null) {
                crop.recycle()
                continue
            }

            if (colorMatch) matchColors(swapped, crop)
            applyMask(swapped)

            val inverse = Matrix()
            m.invert(inverse)
            canvas.drawBitmap(swapped, inverse, paint)

            crop.recycle()
            swapped.recycle()
        }
        return frame
    }

    private fun swap(crop: Bitmap): Bitmap? {
        val data = sourceData ?: return null
        val blob = toBlob(crop, 128, 1f / 255f, 0f)

        OnnxTensor.createTensor(env, FloatBuffer.wrap(blob), longArrayOf(1, 3, 128, 128)).use { target ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(data), sourceDims).use { src ->
                swapper.run(mapOf(targetInput to target, sourceInput to src)).use { result ->
                    val tensor = result.get(0) as OnnxTensor
                    val floats = FloatArray(3 * 128 * 128)
                    tensor.floatBuffer.get(floats)
                    return fromNchw(floats, 128)
                }
            }
        }
    }

    private fun applyMask(face: Bitmap) {
        val canvas = Canvas(face)
        val p = Paint()
        p.xfermode = PorterDuffXfermode(PorterDuff.Mode.DST_IN)
        canvas.drawBitmap(mask, 0f, 0f, p)
    }

    private fun matchColors(face: Bitmap, reference: Bitmap) {
        val a = stats(face)
        val b = stats(reference)
        val px = IntArray(128 * 128)
        face.getPixels(px, 0, 128, 0, 0, 128, 128)

        val gainR = (b[3] / a[3].coerceAtLeast(1f)).coerceIn(0.65f, 1.55f)
        val gainG = (b[4] / a[4].coerceAtLeast(1f)).coerceIn(0.65f, 1.55f)
        val gainB = (b[5] / a[5].coerceAtLeast(1f)).coerceIn(0.65f, 1.55f)
        val biasR = b[0] - gainR * a[0]
        val biasG = b[1] - gainG * a[1]
        val biasB = b[2] - gainB * a[2]

        var i = 0
        while (i < px.size) {
            val col = px[i]
            val r = ((((col shr 16) and 0xFF) * gainR) + biasR).toInt().coerceIn(0, 255)
            val g = ((((col shr 8) and 0xFF) * gainG) + biasG).toInt().coerceIn(0, 255)
            val bl = (((col and 0xFF) * gainB) + biasB).toInt().coerceIn(0, 255)
            px[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or bl
            i++
        }
        face.setPixels(px, 0, 128, 0, 0, 128, 128)
    }

    private fun stats(b: Bitmap): FloatArray {
        var sumR = 0f
        var sumG = 0f
        var sumB = 0f
        var n = 0
        var y = 26
        while (y < 102) {
            var x = 26
            while (x < 102) {
                val c = b.getPixel(x, y)
                sumR += ((c shr 16) and 0xFF).toFloat()
                sumG += ((c shr 8) and 0xFF).toFloat()
                sumB += (c and 0xFF).toFloat()
                n++
                x += 3
            }
            y += 3
        }
        if (n == 0) return floatArrayOf(0f, 0f, 0f, 1f, 1f, 1f)

        val meanR = sumR / n
        val meanG = sumG / n
        val meanB = sumB / n

        var varR = 0f
        var varG = 0f
        var varB = 0f
        y = 26
        while (y < 102) {
            var x = 26
            while (x < 102) {
                val c = b.getPixel(x, y)
                val dr = ((c shr 16) and 0xFF) - meanR
                val dg = ((c shr 8) and 0xFF) - meanG
                val db = (c and 0xFF) - meanB
                varR += dr * dr
                varG += dg * dg
                varB += db * db
                x += 3
            }
            y += 3
        }

        return floatArrayOf(
            meanR, meanG, meanB,
            kotlin.math.sqrt(varR / n).coerceAtLeast(1f),
            kotlin.math.sqrt(varG / n).coerceAtLeast(1f),
            kotlin.math.sqrt(varB / n).coerceAtLeast(1f)
        )
    }

    private fun toBlob(bitmap: Bitmap, size: Int, scale: Float, bias: Float): FloatArray {
        val px = IntArray(size * size)
        bitmap.getPixels(px, 0, size, 0, 0, size, size)
        val plane = size * size
        val out = FloatArray(3 * plane)
        var i = 0
        while (i < px.size) {
            val c = px[i]
            out[i] = (((c shr 16) and 0xFF) * scale) + bias
            out[plane + i] = (((c shr 8) and 0xFF) * scale) + bias
            out[(2 * plane) + i] = ((c and 0xFF) * scale) + bias
            i++
        }
        return out
    }

    private fun fromNchw(data: FloatArray, size: Int): Bitmap {
        val plane = size * size
        val px = IntArray(plane)
        var i = 0
        while (i < plane) {
            val r = (data[i] * 255f).toInt().coerceIn(0, 255)
            val g = (data[plane + i] * 255f).toInt().coerceIn(0, 255)
            val b = (data[(2 * plane) + i] * 255f).toInt().coerceIn(0, 255)
            px[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            i++
        }
        val out = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        out.setPixels(px, 0, size, 0, 0, size, size)
        return out
    }

    private fun keypoints(face: Face): FloatArray? {
        val e1 = face.getLandmark(FaceLandmark.LEFT_EYE)?.position ?: return null
        val e2 = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position ?: return null
        val nose = face.getLandmark(FaceLandmark.NOSE_BASE)?.position ?: return null
        val m1 = face.getLandmark(FaceLandmark.MOUTH_LEFT)?.position ?: return null
        val m2 = face.getLandmark(FaceLandmark.MOUTH_RIGHT)?.position ?: return null

        val eyes = if (e1.x <= e2.x) listOf(e1, e2) else listOf(e2, e1)
        val mouth = if (m1.x <= m2.x) listOf(m1, m2) else listOf(m2, m1)

        val out = floatArrayOf(
            eyes[0].x, eyes[0].y,
            eyes[1].x, eyes[1].y,
            nose.x, nose.y,
            mouth[0].x, mouth[0].y,
            mouth[1].x, mouth[1].y
        )
        if (abs(out[2] - out[0]) < 2f) return null
        return out
    }

    private suspend fun detect(bitmap: Bitmap, accurate: Boolean): List<Face> {
        val detector = if (accurate) accurateDetector else fastDetector
        return detector.process(InputImage.fromBitmap(bitmap, 0)).await()
    }

    override fun close() {
        try { swapper.close() } catch (_: Throwable) {}
        try { recognizer.close() } catch (_: Throwable) {}
        try { options.close() } catch (_: Throwable) {}
        try { fastDetector.close() } catch (_: Throwable) {}
        try { accurateDetector.close() } catch (_: Throwable) {}
    }
}

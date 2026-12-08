package ai.venice.faceswap

import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.util.Size
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

private val Purple = Color(0xFF7C5CFF)
private val Panel = Color(0xFF1A2030)

private enum class Phase { Idle, Working, Done }

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme(primary = Purple)) {
                Box(Modifier.fillMaxSize().background(Color(0xFF0D1220))) { Screen() }
            }
        }
    }
}

private suspend fun loadBitmap(context: android.content.Context, uri: Uri, maxDim: Int): Bitmap =
    withContext(Dispatchers.IO) {
        val source = android.graphics.ImageDecoder.createSource(context.contentResolver, uri)
        android.graphics.ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
            decoder.allocator = android.graphics.ImageDecoder.ALLOCATOR_SOFTWARE
            val w = info.size.width
            val h = info.size.height
            val longest = maxOf(w, h)
            if (longest > maxDim) {
                val ratio = maxDim.toFloat() / longest
                decoder.setTargetSize(
                    (w * ratio).toInt().coerceAtLeast(1),
                    (h * ratio).toInt().coerceAtLeast(1)
                )
            }
        }.copy(Bitmap.Config.ARGB_8888, false)
    }

private suspend fun loadVideoThumb(context: android.content.Context, uri: Uri): Bitmap? =
    withContext(Dispatchers.IO) {
        try {
            context.contentResolver.loadThumbnail(uri, Size(480, 320), null)
        } catch (_: Throwable) {
            null
        }
    }

@Composable
private fun Screen() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    val modelsDir = remember { File(context.filesDir, "models").apply { mkdirs() } }
    val manager = remember { ModelManager(modelsDir) }

    var ready by remember { mutableStateOf(manager.isReady()) }
    var downloadPct by remember { mutableStateOf(-1f) }
    var engine by remember { mutableStateOf<FaceEngine?>(null) }
    var phase by remember { mutableStateOf(Phase.Idle) }
    var progress by remember { mutableStateOf(0f) }
    var status by remember { mutableStateOf("") }
    var error by remember { mutableStateOf<String?>(null) }
    var sourceBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var videoUri by remember { mutableStateOf<Uri?>(null) }
    var videoThumb by remember { mutableStateOf<Bitmap?>(null) }
    var resultUri by remember { mutableStateOf<Uri?>(null) }
    var resultThumb by remember { mutableStateOf<Bitmap?>(null) }
    var swapAll by remember { mutableStateOf(true) }
    var colorMatch by remember { mutableStateOf(true) }
    var maxWidth by remember { mutableIntStateOf(1280) }
    var job by remember { mutableStateOf<Job?>(null) }

    DisposableEffect(Unit) { onDispose { engine?.close() } }

    val imagePicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) {
            error = null
            scope.launch { sourceBitmap = loadBitmap(context, uri, 1600) }
        }
    }

    val videoPicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) {
            videoUri = uri
            error = null
            scope.launch { videoThumb = loadVideoThumb(context, uri) }
        }
    }

    fun start() {
        val video = videoUri ?: return
        error = null
        phase = Phase.Working
        progress = 0f
        status = "Preparing…"

        job = scope.launch {
            try {
                status = "Loading AI models…"
                val eng = engine ?: withContext(Dispatchers.IO) {
                    FaceEngine(modelsDir).also { it.load() }
                }.also { engine = it }

                val source = sourceBitmap
                    ?: throw IllegalStateException("Pick a face photo first.")

                status = "Reading your face…"
                eng.prepareSource(source)

                status = "Swapping faces…"
                val output = File(context.cacheDir, "faceswap_${System.currentTimeMillis()}.mp4")

                val swapper = VideoFaceSwapper(context, eng)
                swapper.process(video, output, maxWidth, swapAll, colorMatch) { p, frame ->
                    progress = p
                    status = "Frame $frame · ${(p * 100).toInt()}%"
                }

                status = "Saving to gallery…"
                val saved = GallerySaver.save(context, output)
                output.delete()

                resultUri = saved
                resultThumb = loadVideoThumb(context, saved)
                phase = Phase.Done
                progress = 1f
                status = "Saved to Movies/FaceSwap"
            } catch (e: Throwable) {
                error = e.message ?: "Something went wrong"
                phase = Phase.Idle
            }
        }
    }

    Column(
        Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(18.dp)
    ) {
        Text("FaceSwap Studio", fontSize = 26.sp, fontWeight = FontWeight.Bold, color = Color.White)
        Text(
            "On-device video face swap. Nothing leaves your phone.",
            fontSize = 13.sp,
            color = Color(0xFF9AA6BF),
            modifier = Modifier.padding(top = 4.dp, bottom = 16.dp)
        )

        Card(colors = CardDefaults.cardColors(containerColor = Panel), modifier = Modifier.fillMaxWidth()) {
            Column(Modifier.padding(14.dp)) {
                Text(
                    if (ready) "AI models ready" else "AI models required (≈700 MB)",
                    color = if (ready) Color(0xFF6EE7A8) else Color.White,
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    if (ready) "inswapper_128 + ArcFace installed."
                    else "One-time download over Wi-Fi. Needs ~2 GB free space.",
                    fontSize = 12.sp,
                    color = Color(0xFF9AA6BF),
                    modifier = Modifier.padding(top = 4.dp)
                )
                if (downloadPct >= 0f) {
                    Spacer(Modifier.height(10.dp))
                    LinearProgressIndicator(progress = { downloadPct }, modifier = Modifier.fillMaxWidth())
                    Text("${(downloadPct * 100).toInt()}%", fontSize = 12.sp, color = Color(0xFF9AA6BF))
                } else if (!ready) {
                    Spacer(Modifier.height(10.dp))
                    Button(onClick = {
                        error = null
                        downloadPct = 0f
                        scope.launch {
                            try {
                                manager.ensureAll { name, p ->
                                    downloadPct = p
                                    status = "Downloading ${if (name.contains("inswapper")) "swap model" else "face encoder"}…"
                                }
                                ready = true
                            } catch (e: Throwable) {
                                error = e.message ?: "Download failed"
                            } finally {
                                downloadPct = -1f
                            }
                        }
                    }) { Text("Download models") }
                }
            }
        }

        Spacer(Modifier.height(12.dp))
        Card(colors = CardDefaults.cardColors(containerColor = Panel), modifier = Modifier.fillMaxWidth()) {
            Column(Modifier.padding(14.dp)) {
                Text("1 · Face to use", fontWeight = FontWeight.SemiBold, color = Color.White)
                Text(
                    "A sharp, well-lit, front-facing portrait works best.",
                    fontSize = 12.sp,
                    color = Color(0xFF9AA6BF)
                )
                Spacer(Modifier.height(10.dp))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    val bmp = sourceBitmap
                    if (bmp != null) {
                        Image(
                            bitmap = bmp.asImageBitmap(),
                            contentDescription = null,
                            contentScale = ContentScale.Crop,
                            modifier = Modifier
                                .width(84.dp)
                                .height(84.dp)
                                .clip(RoundedCornerShape(10.dp))
                        )
                        Spacer(Modifier.width(12.dp))
                    }
                    OutlinedButton(onClick = {
                        imagePicker.launch(
                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                        )
                    }) { Text(if (bmp == null) "Choose photo" else "Change") }
                }
            }
        }

        Spacer(Modifier.height(12.dp))
        Card(colors = CardDefaults.cardColors(containerColor = Panel), modifier = Modifier.fillMaxWidth()) {
            Column(Modifier.padding(14.dp)) {
                Text("2 · Video to swap", fontWeight = FontWeight.SemiBold, color = Color.White)
                Spacer(Modifier.height(10.dp))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    val thumb = videoThumb
                    if (thumb != null) {
                        Image(
                            bitmap = thumb.asImageBitmap(),
                            contentDescription = null,
                            contentScale = ContentScale.Crop,
                            modifier = Modifier
                                .width(120.dp)
                                .height(76.dp)
                                .clip(RoundedCornerShape(10.dp))
                        )
                        Spacer(Modifier.width(12.dp))
                    }
                    OutlinedButton(onClick = {
                        videoPicker.launch(
                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly)
                        )
                    }) { Text(if (thumb == null) "Choose video" else "Change") }
                }
            }
        }

        Spacer(Modifier.height(12.dp))
        Card(colors = CardDefaults.cardColors(containerColor = Panel), modifier = Modifier.fillMaxWidth()) {
            Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text("Options", fontWeight = FontWeight.SemiBold, color = Color.White)
                Row(
                    Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text("Swap every face", color = Color.White, fontSize = 14.sp)
                    Switch(checked = swapAll, onCheckedChange = { swapAll = it })
                }
                Row(
                    Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text("Skin tone matching", color = Color.White, fontSize = 14.sp)
                    Switch(checked = colorMatch, onCheckedChange = { colorMatch = it })
                }
                Row(
                    Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        if (maxWidth >= 1920) "Resolution: full" else "Resolution: ${maxWidth}p-ish",
                        color = Color.White,
                        fontSize = 14.sp
                    )
                    Row {
                        TextButton(onClick = { maxWidth = 1280 }) { Text("720") }
                        TextButton(onClick = { maxWidth = 1920 }) { Text("1080") }
                    }
                }
            }
        }

        Spacer(Modifier.height(18.dp))
        val busy = phase == Phase.Working
        Button(
            onClick = { start() },
            enabled = ready && sourceBitmap != null && videoUri != null && !busy,
            modifier = Modifier.fillMaxWidth().height(52.dp)
        ) {
            if (busy) {
                CircularProgressIndicator(
                    modifier = Modifier.width(20.dp).height(20.dp),
                    color = Color.White,
                    strokeWidth = 2.dp
                )
                Spacer(Modifier.width(10.dp))
                Text("Working…")
            } else {
                Text("Swap faces", fontWeight = FontWeight.Bold)
            }
        }

        if (busy) {
            Spacer(Modifier.height(12.dp))
            LinearProgressIndicator(progress = { progress }, modifier = Modifier.fillMaxWidth())
            Text(status, fontSize = 12.sp, color = Color(0xFF9AA6BF), modifier = Modifier.padding(top = 6.dp))
            TextButton(onClick = {
                job?.cancel()
                phase = Phase.Idle
            }) { Text("Cancel") }
        }

        if (phase == Phase.Done) {
            Spacer(Modifier.height(14.dp))
            Card(colors = CardDefaults.cardColors(containerColor = Panel), modifier = Modifier.fillMaxWidth()) {
                Column(Modifier.padding(14.dp)) {
                    Text("Done", fontWeight = FontWeight.SemiBold, color = Color(0xFF6EE7A8))
                    Text("Saved to Movies/FaceSwap in your gallery.", fontSize = 12.sp, color = Color(0xFF9AA6BF))
                    resultThumb?.let {
                        Spacer(Modifier.height(10.dp))
                        Image(
                            bitmap = it.asImageBitmap(),
                            contentDescription = null,
                            contentScale = ContentScale.Crop,
                            modifier = Modifier.fillMaxWidth().height(160.dp).clip(RoundedCornerShape(10.dp))
                        )
                    }
                    Spacer(Modifier.height(10.dp))
                    Row {
                        Button(onClick = {
                            val uri = resultUri ?: return@Button
                            val intent = android.content.Intent(android.content.Intent.ACTION_SEND).apply {
                                type = "video/mp4"
                                putExtra(android.content.Intent.EXTRA_STREAM, uri)
                                addFlags(android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION)
                            }
                            context.startActivity(
                                android.content.Intent.createChooser(intent, "Share video")
                            )
                        }) { Text("Share") }
                        Spacer(Modifier.width(10.dp))
                        OutlinedButton(onClick = {
                            phase = Phase.Idle
                            resultUri = null
                            resultThumb = null
                        }) { Text("New swap") }
                    }
                }
            }
        }

        error?.let {
            Spacer(Modifier.height(12.dp))
            Card(colors = CardDefaults.cardColors(containerColor = Color(0xFF3A1A22))) {
                Text(it, color = Color(0xFFFF9AA8), modifier = Modifier.padding(12.dp), fontSize = 13.sp)
            }
        }

        Text(
            "Processing runs at roughly 1/3 realtime. Keep the app open and the screen on.",
            fontSize = 11.sp,
            color = Color(0xFF6B7791),
            modifier = Modifier.padding(top = 18.dp, bottom = 8.dp)
        )
    }
}

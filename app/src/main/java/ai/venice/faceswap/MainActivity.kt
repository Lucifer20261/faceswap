package ai.venice.faceswap

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.util.Size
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
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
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
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

private val Purple = Color(0xFF7C5CFF)
private val Panel = Color(0xFF1A2030)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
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

private suspend fun videoDuration(context: android.content.Context, uri: Uri): Long =
    withContext(Dispatchers.IO) {
        val r = MediaMetadataRetriever()
        try {
            r.setDataSource(context, uri)
            r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
        } catch (_: Throwable) {
            0L
        } finally {
            runCatching { r.release() }
        }
    }

private fun formatDuration(ms: Long): String {
    if (ms <= 0) return "unknown length"
    val total = ms / 1000
    val h = total / 3600
    val m = (total % 3600) / 60
    val s = total % 60
    return if (h > 0) "${h}h ${m}m" else if (m > 0) "${m}m ${s}s" else "${s}s"
}

@Composable
private fun Screen() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    val modelsDir = remember { File(context.filesDir, "models").apply { mkdirs() } }
    val manager = remember { ModelManager(modelsDir) }

    var ready by remember { mutableStateOf(manager.isReady()) }
    var downloadPct by remember { mutableStateOf(-1f) }
    var sourceBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var videoUri by remember { mutableStateOf<Uri?>(null) }
    var videoThumb by remember { mutableStateOf<Bitmap?>(null) }
    var videoMs by remember { mutableLongStateOf(0L) }
    var swapAll by remember { mutableStateOf(true) }
    var colorMatch by remember { mutableStateOf(true) }
    var maxWidth by remember { mutableIntStateOf(1280) }
    var strideChoice by remember { mutableIntStateOf(0) }
    var error by remember { mutableStateOf<String?>(null) }

    val state by SwapState.state.collectAsStateWithLifecycle()

    val notifPermission = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { }

    val imagePicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) {
            error = null
            scope.launch { sourceBitmap = loadBitmap(context, uri, 1600) }
        }
    }

    val videoPicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) {
            error = null
            videoUri = uri
            scope.launch {
                videoThumb = loadVideoThumb(context, uri)
                videoMs = videoDuration(context, uri)
            }
        }
    }

    fun start() {
        val video = videoUri ?: return
        val bmp = sourceBitmap ?: return

        error = null
        SwapState.reset()

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            notifPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        }

        scope.launch {
            val path = withContext(Dispatchers.IO) {
                val f = File(context.filesDir, "source.jpg")
                f.outputStream().use { bmp.compress(Bitmap.CompressFormat.JPEG, 95, it) }
                f.absolutePath
            }

            val stride = when (strideChoice) {
                1 -> 1
                2 -> 2
                3 -> 3
                else -> when {
                    videoMs > 40L * 60_000 -> 3
                    videoMs > 12L * 60_000 -> 2
                    else -> 1
                }
            }

            val intent = Intent(context, SwapService::class.java).apply {
                action = SwapService.ACTION_START
                putExtra(SwapService.EXTRA_VIDEO, video.toString())
                putExtra(SwapService.EXTRA_SOURCE, path)
                putExtra(SwapService.EXTRA_STRIDE, stride)
                putExtra(SwapService.EXTRA_WIDTH, maxWidth)
                putExtra(SwapService.EXTRA_ALL, swapAll)
                putExtra(SwapService.EXTRA_COLOR, colorMatch)
            }
            ContextCompat.startForegroundService(context, intent)
        }
    }

    val busy = state.running
    val done = state.finished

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
                                manager.ensureAll { _, p -> downloadPct = p }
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
                if (videoMs > 0) {
                    Text(formatDuration(videoMs), fontSize = 12.sp, color = Color(0xFF9AA6BF))
                }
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
                if (videoMs > 30L * 60_000) {
                    Spacer(Modifier.height(8.dp))
                    Text(
                        "Long clip: several hours of processing. Use a charger.",
                        fontSize = 12.sp,
                        color = Color(0xFFFFC46B)
                    )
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
                        if (maxWidth >= 1920) "Resolution: 1080p" else "Resolution: 720p",
                        color = Color.White,
                        fontSize = 14.sp
                    )
                    Row {
                        TextButton(onClick = { maxWidth = 1280 }) { Text("720") }
                        TextButton(onClick = { maxWidth = 1920 }) { Text("1080") }
                    }
                }
                Row(
                    Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        when (strideChoice) {
                            1 -> "Frames: every one"
                            2 -> "Frames: every 2nd"
                            3 -> "Frames: every 3rd"
                            else -> "Frames: auto"
                        },
                        color = Color.White,
                        fontSize = 14.sp
                    )
                    Row {
                        TextButton(onClick = { strideChoice = 0 }) { Text("Auto") }
                        TextButton(onClick = { strideChoice = 2 }) { Text("2") }
                        TextButton(onClick = { strideChoice = 3 }) { Text("3") }
                    }
                }
            }
        }

        Spacer(Modifier.height(18.dp))
        Button(
            onClick = { start() },
            enabled = ready && sourceBitmap != null && videoUri != null && !busy,
            modifier = Modifier.fillMaxWidth().height(52.dp)
        ) {
            Text(if (busy) "Working…" else "Swap faces", fontWeight = FontWeight.Bold)
        }

        if (busy) {
            Spacer(Modifier.height(12.dp))
            LinearProgressIndicator(progress = { state.progress }, modifier = Modifier.fillMaxWidth())
            Text(
                "${state.status} · ${if (state.etaSeconds > 0) "${state.etaSeconds / 60} min left" else "estimating…"}",
                fontSize = 12.sp,
                color = Color(0xFF9AA6BF),
                modifier = Modifier.padding(top = 6.dp)
            )
            Text(
                "You can leave the app — it keeps running from the notification.",
                fontSize = 11.sp,
                color = Color(0xFF6B7791)
            )
            TextButton(onClick = {
                context.startService(
                    Intent(context, SwapService::class.java).setAction(SwapService.ACTION_CANCEL)
                )
            }) { Text("Cancel") }
        }

        if (done) {
            Spacer(Modifier.height(14.dp))
            Card(colors = CardDefaults.cardColors(containerColor = Panel), modifier = Modifier.fillMaxWidth()) {
                Column(Modifier.padding(14.dp)) {
                    Text("Done", fontWeight = FontWeight.SemiBold, color = Color(0xFF6EE7A8))
                    Text("Saved to Movies/FaceSwap.", fontSize = 12.sp, color = Color(0xFF9AA6BF))
                    Spacer(Modifier.height(10.dp))
                    Row {
                        Button(onClick = {
                            val uri = state.outputUri ?: return@Button
                            val intent = Intent(Intent.ACTION_SEND).apply {
                                type = "video/mp4"
                                putExtra(Intent.EXTRA_STREAM, Uri.parse(uri))
                                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                            }
                            context.startActivity(Intent.createChooser(intent, "Share video"))
                        }) { Text("Share") }
                        Spacer(Modifier.width(10.dp))
                        OutlinedButton(onClick = { SwapState.reset() }) { Text("New swap") }
                    }
                }
            }
        }

        val shown = error ?: state.error
        if (shown != null) {
            Spacer(Modifier.height(12.dp))
            Card(colors = CardDefaults.cardColors(containerColor = Color(0xFF3A1A22))) {
                Text(shown, color = Color(0xFFFF9AA8), modifier = Modifier.padding(12.dp), fontSize = 13.sp)
            }
        }

        Text(
            "1 hour of video ≈ 2–5 hours of processing. Charger on, screen off is fine.",
            fontSize = 11.sp,
            color = Color(0xFF6B7791),
            modifier = Modifier.padding(top = 18.dp, bottom = 8.dp)
        )
    }
}

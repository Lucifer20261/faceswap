package ai.venice.faceswap

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Environment
import android.os.IBinder
import android.os.PowerManager
import android.provider.MediaStore
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import java.io.File

object SwapState {
    data class Snapshot(
        val running: Boolean = false,
        val progress: Float = 0f,
        val etaSeconds: Long = -1L,
        val framesDone: Long = 0L,
        val status: String = "",
        val outputUri: String? = null,
        val error: String? = null,
        val finished: Boolean = false
    )

    private val _state = MutableStateFlow(Snapshot())
    val state: StateFlow<Snapshot> = _state

    fun update(block: (Snapshot) -> Snapshot) {
        _state.value = block(_state.value)
    }

    fun reset() {
        _state.value = Snapshot()
    }
}

class SwapService : Service() {

    companion object {
        const val ACTION_START = "ai.venice.faceswap.START"
        const val ACTION_CANCEL = "ai.venice.faceswap.CANCEL"

        const val EXTRA_VIDEO = "video"
        const val EXTRA_SOURCE = "source"
        const val EXTRA_STRIDE = "stride"
        const val EXTRA_WIDTH = "width"
        const val EXTRA_ALL = "all"
        const val EXTRA_COLOR = "color"

        private const val CHANNEL = "swap"
        private const val NOTIF_ID = 41
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var job: Job? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private var swapper: VideoFaceSwapper? = null
    private var engineRef: FaceEngine? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_CANCEL -> {
                swapper?.cancel()
                job?.cancel()
                SwapState.update { it.copy(running = false, status = "Cancelled", finished = false) }
                notify("Cancelled", "Processing stopped", 0f, false)
                stopSelf()
            }
            else -> if (intent != null) start(intent)
        }
        return START_NOT_STICKY
    }

    private fun start(intent: Intent) {
        if (job?.isActive == true) return

        val videoUri = Uri.parse(intent.getStringExtra(EXTRA_VIDEO) ?: return)
        val sourcePath = intent.getStringExtra(EXTRA_SOURCE) ?: return
        val stride = intent.getIntExtra(EXTRA_STRIDE, 1).coerceAtLeast(1)
        val maxWidth = intent.getIntExtra(EXTRA_WIDTH, 1280)
        val swapAll = intent.getBooleanExtra(EXTRA_ALL, true)
        val colorMatch = intent.getBooleanExtra(EXTRA_COLOR, true)

        createChannel()
        startForegroundCompat("Preparing…", 0f)

        wakeLock = (getSystemService(Context.POWER_SERVICE) as PowerManager)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "FaceSwap:swap")
            .apply { setReferenceCounted(false); acquire(12L * 60L * 60L * 1000L) }

        SwapState.reset()
        SwapState.update { it.copy(running = true, status = "Preparing…") }

        job = scope.launch {
            var outputUri: Uri? = null
            try {
                val engine = FaceEngine(File(filesDir, "models")).also { it.load() }
                engineRef = engine

                val source = BitmapFactory.decodeFile(sourcePath)
                    ?: throw IllegalStateException("Source photo is unreadable")

                SwapState.update { it.copy(status = "Reading your face…") }
                engine.prepareSource(source)

                val worker = VideoFaceSwapper(this@SwapService, engine)
                swapper = worker

                val meta = worker.readMeta(videoUri)
                val segCount = worker.segmentCount(meta)

                val jobDir = File(filesDir, "job").apply { mkdirs() }
                if (!File(jobDir, VideoFaceSwapper.STATE_FILE).exists()) {
                    jobDir.listFiles()?.forEach { it.delete() }
                }

                val totalFrames = (meta.durationUs / 1_000_000.0 * meta.fps / stride)
                    .toLong().coerceAtLeast(1)
                val started = System.currentTimeMillis()

                SwapState.update { it.copy(status = "Swapping faces…") }

                worker.buildSegments(
                    input = videoUri,
                    jobDir = jobDir,
                    meta = meta,
                    stride = stride,
                    maxWidth = maxWidth,
                    swapAll = swapAll,
                    colorMatch = colorMatch
                ) { done, ptsUs ->
                    val progress = (ptsUs.toFloat() / meta.durationUs).coerceIn(0f, 1f)
                    val elapsed = (System.currentTimeMillis() - started) / 1000.0
                    val rate = if (elapsed > 3) done / elapsed else 0.0
                    val remaining = if (rate > 0.05) ((totalFrames - done) / rate).toLong() else -1L

                    SwapState.update {
                        it.copy(
                            progress = progress,
                            framesDone = done,
                            etaSeconds = remaining,
                            status = "Swapping… ${(progress * 100).toInt()}%"
                        )
                    }
                    notify("Swapping faces", "${(progress * 100).toInt()}% · ${formatEta(remaining)}", progress, true)
                }

                SwapState.update { it.copy(status = "Saving to gallery…") }

                val values = ContentValues().apply {
                    put(MediaStore.Video.Media.DISPLAY_NAME, "faceswap_${System.currentTimeMillis()}.mp4")
                    put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                    put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/FaceSwap")
                    put(MediaStore.Video.Media.IS_PENDING, 1)
                }
                val resolver = contentResolver
                val uri = resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
                    ?: throw IllegalStateException("Could not create the output file")
                outputUri = uri

                resolver.openFileDescriptor(uri, "rw")!!.use { pfd ->
                    worker.concat(videoUri, jobDir, pfd.fileDescriptor, meta, segCount)
                }

                values.clear()
                values.put(MediaStore.Video.Media.IS_PENDING, 0)
                resolver.update(uri, values, null, null)

                jobDir.listFiles()?.forEach { it.delete() }
                File(sourcePath).delete()

                SwapState.update {
                    it.copy(
                        running = false,
                        finished = true,
                        progress = 1f,
                        outputUri = uri.toString(),
                        status = "Saved to Movies/FaceSwap"
                    )
                }
                notify("Face swap complete", "Saved to Movies/FaceSwap", 1f, false, uri)
            } catch (e: Throwable) {
                outputUri?.let { runCatching { contentResolver.delete(it, null, null) } }
                SwapState.update { it.copy(running = false, error = e.message ?: "Processing failed") }
                notify("Face swap failed", e.message ?: "Processing failed", 0f, false)
            } finally {
                runCatching { wakeLock?.release() }
                runCatching { engineRef?.close() }
                engineRef = null
                ServiceCompat.stopForeground(this@SwapService, ServiceCompat.STOP_FOREGROUND_DETACH)
                stopSelf()
            }
        }
    }

    private fun formatEta(seconds: Long): String {
        if (seconds <= 0) return "estimating…"
        val m = seconds / 60
        val s = seconds % 60
        return if (m > 0) "${m}m ${s}s left" else "${s}s left"
    }

    private fun createChannel() {
        val manager = getSystemService(NotificationManager::class.java)
        if (manager.getNotificationChannel(CHANNEL) == null) {
            manager.createNotificationChannel(
                NotificationChannel(CHANNEL, "Face swap", NotificationManager.IMPORTANCE_LOW)
            )
        }
    }

    private fun builder(title: String, text: String, progress: Float, ongoing: Boolean): Notification {
        val cancelIntent = PendingIntent.getService(
            this, 1,
            Intent(this, SwapService::class.java).setAction(ACTION_CANCEL),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val openIntent = PendingIntent.getActivity(
            this, 2,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )

        val b = NotificationCompat.Builder(this, CHANNEL)
            .setContentTitle(title)
            .setContentText(text)
            .setSmallIcon(android.R.drawable.stat_sys_upload)
            .setOnlyAlertOnce(true)
            .setOngoing(ongoing)
            .setContentIntent(openIntent)

        if (ongoing) {
            b.setProgress(100, (progress * 100).toInt(), false)
            b.addAction(0, "Cancel", cancelIntent)
        }
        return b.build()
    }

    private fun startForegroundCompat(title: String, progress: Float) {
        ServiceCompat.startForeground(
            this, NOTIF_ID, builder(title, "", progress, true),
            ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
        )
    }

    private fun notify(title: String, text: String, progress: Float, ongoing: Boolean, uri: Uri? = null) {
        val n = builder(title, text, progress, ongoing)
        if (uri != null) {
            val view = PendingIntent.getActivity(
                this, 3,
                Intent(Intent.ACTION_VIEW).setDataAndType(uri, "video/mp4"),
                PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
            )
            n.contentIntent = view
        }
        (getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager).notify(NOTIF_ID, n)
    }

    override fun onDestroy() {
        scope.cancel()
        super.onDestroy()
    }
}

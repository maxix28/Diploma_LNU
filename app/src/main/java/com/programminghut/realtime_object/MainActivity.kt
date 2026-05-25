package com.programminghut.realtime_object

import android.annotation.SuppressLint
import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.graphics.*
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.os.*
import android.util.Log
import android.view.Surface
import android.view.TextureView
import android.widget.ImageView
import android.widget.RadioGroup
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.programminghut.realtime_object.ml.SsdMobilenetV11Metadata1
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.image.ops.ResizeOp
import java.io.BufferedReader
import java.io.FileReader
import java.nio.ByteBuffer
import java.nio.ByteOrder

class MainActivity : AppCompatActivity() {

    lateinit var labels: List<String>
    var colors = listOf<Int>(
        Color.BLUE, Color.GREEN, Color.RED, Color.CYAN, Color.GRAY, Color.BLACK,
        Color.DKGRAY, Color.MAGENTA, Color.YELLOW, Color.RED
    )
    val paint = Paint()
    lateinit var imageProcessor: ImageProcessor
    lateinit var bitmap: Bitmap
    lateinit var imageView: ImageView
    lateinit var cameraDevice: CameraDevice
    lateinit var handler: Handler
    lateinit var cameraManager: CameraManager
    lateinit var textureView: TextureView
    lateinit var model: SsdMobilenetV11Metadata1
    private lateinit var poseInterpreter: Interpreter
    private lateinit var modeGroup: RadioGroup
    private var detectionMode = DetectionMode.OBJECT
    private var isCameraOpened = false
    private val cameraPermissionRequestCode = 101
    private val poseInputSize = 192
    private val poseScoreThreshold = 0.3f
    private val poseConnections = listOf(
        5 to 7, 7 to 9, 6 to 8, 8 to 10, 5 to 6,
        5 to 11, 6 to 12, 11 to 12, 11 to 13,
        13 to 15, 12 to 14, 14 to 16
    )

    // ----- НОВІ ПОЛЯ ДЛЯ МОНІТОРИНГУ -----
    private lateinit var cpuTextView: TextView
    private lateinit var ramTextView: TextView
    private lateinit var batteryTextView: TextView

    private val updateHandler = Handler(Looper.getMainLooper())
    private val updateIntervalMs = 2000L // 2 секунди
    private val updateRunnable = object : Runnable {
        override fun run() {
            updatePerformanceMetrics()
            updateHandler.postDelayed(this, updateIntervalMs)
        }
    }
    // -------------------------------------

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        // ----- ІНІЦІАЛІЗАЦІЯ TextView ДЛЯ ПОКАЗНИКІВ -----
        cpuTextView = findViewById(R.id.text_cpu_usage)
        ramTextView = findViewById(R.id.text_ram_usage)
        batteryTextView = findViewById(R.id.text_battery_usage)
        modeGroup = findViewById(R.id.mode_group)
        // -------------------------------------------------

        modeGroup.setOnCheckedChangeListener { _, checkedId ->
            detectionMode = when (checkedId) {
                R.id.radio_camera -> DetectionMode.CAMERA
                R.id.radio_pose -> DetectionMode.POSE
                else -> DetectionMode.OBJECT
            }
        }

        labels = FileUtil.loadLabels(this, "labels.txt")
        imageProcessor = ImageProcessor.Builder().add(ResizeOp(300, 300, ResizeOp.ResizeMethod.BILINEAR)).build()
        model = SsdMobilenetV11Metadata1.newInstance(this)
        poseInterpreter = Interpreter(FileUtil.loadMappedFile(this, "movenet_lightning.tflite"))
        cameraManager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val handlerThread = HandlerThread("videoThread")
        handlerThread.start()
        handler = Handler(handlerThread.looper)

        imageView = findViewById(R.id.imageView)

        textureView = findViewById(R.id.textureView)
        textureView.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(p0: SurfaceTexture, p1: Int, p2: Int) {
                open_camera()
            }

            override fun onSurfaceTextureSizeChanged(p0: SurfaceTexture, p1: Int, p2: Int) {}

            override fun onSurfaceTextureDestroyed(p0: SurfaceTexture): Boolean {
                return false
            }

            override fun onSurfaceTextureUpdated(p0: SurfaceTexture) {
                bitmap = textureView.bitmap ?: return
                val mutable = bitmap.copy(Bitmap.Config.ARGB_8888, true)
                val canvas = Canvas(mutable)

                when (detectionMode) {
                    DetectionMode.CAMERA -> Unit
                    DetectionMode.OBJECT -> drawObjectDetection(bitmap, canvas, mutable.width, mutable.height)
                    DetectionMode.POSE -> drawPoseDetection(bitmap, canvas, mutable.width, mutable.height)
                }

                imageView.setImageBitmap(mutable)
            }
        }

        get_permission()
    }

    // ----- ДОДАЄМО onResume ТА onPause ДЛЯ ЗАПУСКУ/ЗУПИНКИ МОНІТОРИНГУ -----
    override fun onResume() {
        super.onResume()
        updateHandler.post(updateRunnable)
    }

    override fun onPause() {
        super.onPause()
        updateHandler.removeCallbacks(updateRunnable)
    }
    // ----------------------------------------------------------------------

    override fun onDestroy() {
        super.onDestroy()
        model.close()
        if (::poseInterpreter.isInitialized) {
            poseInterpreter.close()
        }
    }

    @SuppressLint("MissingPermission")
    fun open_camera() {
        if (!hasCameraPermission() || isCameraOpened || cameraManager.cameraIdList.isEmpty()) {
            return
        }

        cameraManager.openCamera(cameraManager.cameraIdList[0], object : CameraDevice.StateCallback() {
            override fun onOpened(p0: CameraDevice) {
                cameraDevice = p0
                isCameraOpened = true

                var surfaceTexture = textureView.surfaceTexture
                var surface = Surface(surfaceTexture)

                var captureRequest = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                captureRequest.addTarget(surface)

                cameraDevice.createCaptureSession(listOf(surface), object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(p0: CameraCaptureSession) {
                        p0.setRepeatingRequest(captureRequest.build(), null, null)
                    }

                    override fun onConfigureFailed(p0: CameraCaptureSession) {}
                }, handler)
            }

            override fun onDisconnected(p0: CameraDevice) {
                isCameraOpened = false
                p0.close()
            }

            override fun onError(p0: CameraDevice, p1: Int) {
                isCameraOpened = false
                p0.close()
            }
        }, handler)
    }

    fun get_permission() {
        if (hasCameraPermission()) {
            if (textureView.isAvailable) {
                open_camera()
            }
        } else {
            requestPermissions(arrayOf(android.Manifest.permission.CAMERA), cameraPermissionRequestCode)
        }
    }

    private fun hasCameraPermission(): Boolean {
        return ContextCompat.checkSelfPermission(this, android.Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == cameraPermissionRequestCode && grantResults.isNotEmpty()) {
            if (grantResults[0] == PackageManager.PERMISSION_GRANTED && textureView.isAvailable) {
                open_camera()
            }
        }
    }

    private fun drawObjectDetection(sourceBitmap: Bitmap, canvas: Canvas, width: Int, height: Int) {
        var image = TensorImage.fromBitmap(sourceBitmap)
        image = imageProcessor.process(image)

        val outputs = model.process(image)
        val locations = outputs.locationsAsTensorBuffer.floatArray
        val classes = outputs.classesAsTensorBuffer.floatArray
        val scores = outputs.scoresAsTensorBuffer.floatArray

        paint.textSize = height / 15f
        paint.strokeWidth = height / 85f
        scores.forEachIndexed { index, score ->
            val locationIndex = index * 4
            if (score > 0.5) {
                paint.color = colors[index % colors.size]
                paint.style = Paint.Style.STROKE
                canvas.drawRect(
                    RectF(
                        locations[locationIndex + 1] * width,
                        locations[locationIndex] * height,
                        locations[locationIndex + 3] * width,
                        locations[locationIndex + 2] * height
                    ), paint
                )
                paint.style = Paint.Style.FILL
                canvas.drawText(
                    labels[classes[index].toInt()] + " " + String.format("%.2f", score),
                    locations[locationIndex + 1] * width,
                    locations[locationIndex] * height,
                    paint
                )
            }
        }
    }

    private fun drawPoseDetection(sourceBitmap: Bitmap, canvas: Canvas, width: Int, height: Int) {
        val inputBuffer = createPoseInputBuffer(sourceBitmap)
        val output = Array(1) { Array(1) { Array(17) { FloatArray(3) } } }
        poseInterpreter.run(inputBuffer, output)

        val keypoints = output[0][0]
        paint.strokeWidth = height / 120f
        paint.style = Paint.Style.STROKE
        paint.color = Color.GREEN
        poseConnections.forEach { (start, end) ->
            val startPoint = keypoints[start]
            val endPoint = keypoints[end]
            if (startPoint[2] > poseScoreThreshold && endPoint[2] > poseScoreThreshold) {
                canvas.drawLine(
                    startPoint[1] * width,
                    startPoint[0] * height,
                    endPoint[1] * width,
                    endPoint[0] * height,
                    paint
                )
            }
        }

        paint.style = Paint.Style.FILL
        paint.color = Color.YELLOW
        val pointRadius = height / 80f
        keypoints.forEach { point ->
            if (point[2] > poseScoreThreshold) {
                canvas.drawCircle(point[1] * width, point[0] * height, pointRadius, paint)
            }
        }
    }

    private fun createPoseInputBuffer(sourceBitmap: Bitmap): ByteBuffer {
        val inputType = poseInterpreter.getInputTensor(0).dataType()
        val bytesPerChannel = if (inputType == DataType.UINT8) 1 else 4
        val inputBuffer = ByteBuffer.allocateDirect(1 * poseInputSize * poseInputSize * 3 * bytesPerChannel)
        inputBuffer.order(ByteOrder.nativeOrder())

        val resizedBitmap = Bitmap.createScaledBitmap(sourceBitmap, poseInputSize, poseInputSize, true)
        val pixels = IntArray(poseInputSize * poseInputSize)
        resizedBitmap.getPixels(pixels, 0, poseInputSize, 0, 0, poseInputSize, poseInputSize)

        pixels.forEach { pixel ->
            val red = Color.red(pixel)
            val green = Color.green(pixel)
            val blue = Color.blue(pixel)
            if (inputType == DataType.UINT8) {
                inputBuffer.put(red.toByte())
                inputBuffer.put(green.toByte())
                inputBuffer.put(blue.toByte())
            } else {
                inputBuffer.putFloat(red.toFloat())
                inputBuffer.putFloat(green.toFloat())
                inputBuffer.putFloat(blue.toFloat())
            }
        }

        inputBuffer.rewind()
        return inputBuffer
    }

    // ===================== НОВІ МЕТОДИ ДЛЯ МОНІТОРИНГУ =====================
    private fun updatePerformanceMetrics() {
        Thread {
            val cpuText = getCpuInfo()
            val ramText = getRamInfo()
            val batteryText = getBatteryInfo()

            runOnUiThread {
                cpuTextView.text = cpuText
                ramTextView.text = ramText
                batteryTextView.text = batteryText
            }
        }.start()
    }

    private fun getCpuInfo(): String {
        val overall = tryGetOverallCpuUsage()
        if (overall != null) return overall
        val process = tryGetProcessCpuUsage()
        if (process != null) return process
        return "CPU: N/A"
    }

    private fun tryGetOverallCpuUsage(): String? {
        return try {
            val stat1 = readOverallCpuStat() ?: return null
            Thread.sleep(500)
            val stat2 = readOverallCpuStat() ?: return null

            val totalDiff = stat2.total - stat1.total
            val idleDiff = stat2.idle - stat1.idle
            if (totalDiff == 0L) return null

            val cpuPercent = (totalDiff - idleDiff) * 100.0 / totalDiff
            String.format("CPU: %.1f%%", cpuPercent)
        } catch (e: Exception) {
            Log.e("Performance", "Error reading overall CPU", e)
            null
        }
    }

    private fun readOverallCpuStat(): CpuStat? {
        return try {
            val reader = BufferedReader(FileReader("/proc/stat"))
            val line = reader.readLine() ?: return null
            reader.close()
            val parts = line.split("\\s+".toRegex())
            if (parts.size < 5 || parts[0] != "cpu") return null

            val user = parts[1].toLong()
            val nice = parts[2].toLong()
            val system = parts[3].toLong()
            val idle = parts[4].toLong()
            val iowait = if (parts.size > 5) parts[5].toLong() else 0
            val irq = if (parts.size > 6) parts[6].toLong() else 0
            val softirq = if (parts.size > 7) parts[7].toLong() else 0
            val steal = if (parts.size > 8) parts[8].toLong() else 0
            val guest = if (parts.size > 9) parts[9].toLong() else 0
            val guestNice = if (parts.size > 10) parts[10].toLong() else 0

            val total = user + nice + system + idle + iowait + irq + softirq + steal + guest + guestNice
            val idleAll = idle + iowait
            CpuStat(total, idleAll)
        } catch (e: Exception) {
            Log.e("Performance", "Error reading /proc/stat", e)
            null
        }
    }

    private fun tryGetProcessCpuUsage(): String? {
        return try {
            val pid = android.os.Process.myPid()
            val stat1 = readProcessStat(pid) ?: return null
            Thread.sleep(500)
            val stat2 = readProcessStat(pid) ?: return null

            val totalTime1 = stat1.utime + stat1.stime
            val totalTime2 = stat2.utime + stat2.stime
            val cpuTimeDiff = totalTime2 - totalTime1
            if (cpuTimeDiff == 0L) return null

            val hertz = 100L
            val intervalSec = 0.5
            val cores = Runtime.getRuntime().availableProcessors()

            val cpuPercent = cpuTimeDiff * 100.0 / (intervalSec * hertz) / cores
            String.format("CPU (процес): %.1f%%", cpuPercent)
        } catch (e: Exception) {
            Log.e("Performance", "Error reading process CPU", e)
            null
        }
    }

    private fun readProcessStat(pid: Int): ProcessStat? {
        return try {
            val reader = BufferedReader(FileReader("/proc/$pid/stat"))
            val line = reader.readLine()
            reader.close()

            val openParen = line.indexOf('(')
            val closeParen = line.lastIndexOf(')')
            if (openParen == -1 || closeParen == -1) return null

            val afterComm = line.substring(closeParen + 1).trim()
            val tokens = afterComm.split(" ")
            if (tokens.size < 15) return null

            val utime = tokens[12].toLong()
            val stime = tokens[13].toLong()
            ProcessStat(utime, stime)
        } catch (e: Exception) {
            Log.e("Performance", "Error reading /proc/$pid/stat", e)
            null
        }
    }

    private fun getRamInfo(): String {
        return try {
            val activityManager = getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
            val memoryInfo = ActivityManager.MemoryInfo()
            activityManager.getMemoryInfo(memoryInfo)

            val total = memoryInfo.totalMem
            val available = memoryInfo.availMem
            val used = total - available
            val percent = used * 100.0 / total
            val usedGB = used / (1024.0 * 1024.0 * 1024.0)
            val totalGB = total / (1024.0 * 1024.0 * 1024.0)

            String.format("RAM: %.2f GB / %.2f GB (%.1f%%)", usedGB, totalGB, percent)
        } catch (e: Exception) {
            Log.e("Performance", "Error reading RAM info", e)
            "RAM: N/A"
        }
    }

    private fun getBatteryInfo(): String {
        return try {
            val batteryIntent = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            if (batteryIntent == null) return "Батарея: N/A"

            val level = batteryIntent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
            val scale = batteryIntent.getIntExtra(BatteryManager.EXTRA_SCALE, -1)
            val batteryPct = if (level != -1 && scale != -1) {
                level * 100 / scale
            } else {
                -1
            }

            val temperature = batteryIntent.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1)
            val temperatureC = if (temperature != -1) temperature / 10.0 else null

            val status = batteryIntent.getIntExtra(BatteryManager.EXTRA_STATUS, -1)
            val chargingStatus = when (status) {
                BatteryManager.BATTERY_STATUS_CHARGING -> "🔌 Заряджається"
                BatteryManager.BATTERY_STATUS_DISCHARGING -> "🔋 Розряджається"
                BatteryManager.BATTERY_STATUS_FULL -> "🔋 Повністю"
                BatteryManager.BATTERY_STATUS_NOT_CHARGING -> "🔋 Не заряджається"
                else -> "🔋 Невідомо"
            }

            val levelText = if (batteryPct != -1) "$batteryPct%" else "?"
            val tempText = temperatureC?.let { "${it}°C" } ?: "?"
            "Батарея: $levelText | $tempText | $chargingStatus"
        } catch (e: Exception) {
            Log.e("Performance", "Error reading battery info", e)
            "Батарея: N/A"
        }
    }

    // Допоміжні класи даних
    data class CpuStat(val total: Long, val idle: Long)
    data class ProcessStat(val utime: Long, val stime: Long)

    enum class DetectionMode {
        CAMERA,
        OBJECT,
        POSE
    }
}

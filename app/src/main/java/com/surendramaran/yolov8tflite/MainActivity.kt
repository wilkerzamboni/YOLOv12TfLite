package com.surendramaran.yolov8tflite

// --- IMPORTAÇÕES ---
// Importação das bibliotecas e classes necessárias para o funcionamento do aplicativo,
// incluindo componentes do Android SDK para UI, Câmera, Voz e Permissões.
import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import android.view.MotionEvent
import android.view.View
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.surendramaran.yolov8tflite.Constants.LABELS_PATH
import com.surendramaran.yolov8tflite.Constants.MODEL_PATH
import com.surendramaran.yolov8tflite.databinding.ActivityMainBinding
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * MainActivity: A tela principal e o "cérebro" do aplicativo.
 *
 * Herda de [AppCompatActivity], a classe base para uma tela interativa no Android.
 *
 * Implementa as seguintes interfaces (contratos) para "ouvir" e reagir a eventos:
 * - [Detector.DetectorListener]: Para receber os resultados do detector de objetos.
 * - [TextToSpeech.OnInitListener]: Para ser notificada quando o motor de texto em voz (TTS) está pronto.
 */
class MainActivity : AppCompatActivity(), Detector.DetectorListener, TextToSpeech.OnInitListener {

    // --- PROPRIEDADES DA CLASSE ---
    // Variáveis que armazenam o estado e as ferramentas utilizadas pela Activity durante sua execução.

    // 'binding': Objeto que faz a ponte entre o código Kotlin e o layout XML (activity_main.xml),
    // permitindo o acesso aos componentes da interface de forma segura.
    private lateinit var binding: ActivityMainBinding

    // Flag para indicar o uso da câmera frontal. Neste caso, definida como 'false' para usar sempre a traseira.
    private val isFrontCamera = false

    // Variáveis da biblioteca CameraX para gerenciamento da câmera.
    private var preview: Preview? = null // Responsável pela exibição da imagem da câmera na tela.
    private var imageAnalyzer: ImageAnalysis? = null // Responsável pelo processamento dos frames da câmera.
    private var camera: Camera? = null // Representa a câmera física ativa.
    private var cameraProvider: ProcessCameraProvider? = null // Gerencia o ciclo de vida e a seleção da câmera.

    // Instância da classe customizada que encapsula a lógica do modelo TensorFlow Lite.
    private lateinit var detector: Detector

    // Executor de thread única. Usado para executar a análise da câmera em segundo plano,
    // evitando o congelamento da interface do usuário (UI Thread).
    private lateinit var cameraExecutor: ExecutorService

    // Motor de conversão de texto em voz (Text-to-Speech) do Android.
    private var textToSpeech: TextToSpeech? = null

    // Armazena o nome do objeto que está sendo procurado.
    private var targetObject: String? = null

    // Flag de controle para garantir que o anúncio "objeto encontrado" seja feito apenas uma vez por aparição.
    private var isObjectFoundAnnounced: Boolean = false

    // Contador utilizado para a otimização de pular frames, processando apenas 1 a cada 3.
    private var frameCounter = 0

    // Sistema de reconhecimento de voz integrado diretamente no app, para maior controle.
    private var speechRecognizer: SpeechRecognizer? = null

    // 'Intent' (configuração) reutilizável para iniciar a escuta de voz.
    private lateinit var speechRecognizerIntent: Intent

    // Armazena o texto inicial do botão para restauração posterior.
    private lateinit var initialButtonText: String

    // Conjunto de objetos que o app pode reconhecer, carregado dinamicamente do arquivo de labels.
    private var validObjects: Set<String> = setOf()

    // 'Handler' associado à thread principal (Looper.getMainLooper()), usado como um agendador de tarefas.
    private val timerHandler = Handler(Looper.getMainLooper())

    // Tarefas (Runnables) a serem agendadas pelo Handler para os lembretes por tempo.
    private lateinit var initialTimeoutRunnable: Runnable
    private lateinit var recurringReminderRunnable: Runnable


    // --- MÉTODOS DO CICLO DE VIDA ---

    /**
     * 'onCreate' é o ponto de entrada da Activity. É chamado pelo Android quando a tela é criada pela primeira vez.
     * Toda a configuração inicial é realizada aqui.
     */
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        initialButtonText = binding.speakAndSearchButton.text.toString()

        detector = Detector(baseContext, MODEL_PATH, LABELS_PATH, this)
        detector.setup()

        validObjects = detector.labels.map { it.lowercase(Locale.getDefault()) }.toSet()

        textToSpeech = TextToSpeech(this, this)
        setupUtteranceListener()

        setupTimerRunnables()
        setupSpeechRecognizer()
        setupButtonListener()
        cameraExecutor = Executors.newSingleThreadExecutor()

        if (!allPermissionsGranted()) {
            requestPermissionLauncher.launch(REQUIRED_PERMISSIONS)
        }
    }

    /**
     * 'onDestroy' é chamado quando a Activity está prestes a ser destruída.
     * É fundamental liberar recursos para evitar vazamentos de memória (memory leaks).
     */
    override fun onDestroy() {
        super.onDestroy()
        textToSpeech?.stop()
        textToSpeech?.shutdown()
        detector.clear()
        cameraExecutor.shutdown()
        speechRecognizer?.destroy()
        stopNotFoundTimers()
    }

    // --- MÉTODOS DE CONFIGURAÇÃO E LÓGICA PRINCIPAL ---

    /**
     * Configura o reconhecedor de voz integrado (SpeechRecognizer).
     */
    private fun setupSpeechRecognizer() {
        if (!SpeechRecognizer.isRecognitionAvailable(this)) {
            Toast.makeText(this, "Reconhecimento de voz não disponível", Toast.LENGTH_LONG).show()
            return
        }

        speechRecognizer = SpeechRecognizer.createSpeechRecognizer(this)

        speechRecognizerIntent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, "pt-BR")
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
        }

        // Define o 'RecognitionListener', a interface que recebe os eventos do reconhecimento.
        speechRecognizer?.setRecognitionListener(object : RecognitionListener {

            // Chamado quando o microfone está ativado e pronto para receber a fala.
            override fun onReadyForSpeech(params: Bundle?) {
                binding.speakAndSearchButton.text = "Ouvindo..."
                vibrate()
            }

            // Chamado quando um resultado final e bem-sucedido é obtido.
            override fun onResults(results: Bundle?) {
                binding.speakAndSearchButton.text = initialButtonText
                val matches = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                if (!matches.isNullOrEmpty()) {
                    val potentialObject = matches[0].lowercase(Locale.getDefault())
                    if (validObjects.contains(potentialObject)) {
                        targetObject = potentialObject
                        isObjectFoundAnnounced = false
                        speakOut("Procurando $targetObject")
                        binding.speakAndSearchButton.visibility = View.GONE
                        binding.viewFinder.visibility = View.VISIBLE
                        binding.overlay.visibility = View.VISIBLE
                        startCamera()
                        startNotFoundTimers()
                    } else {
                        speakOut("Objeto não cadastrado, tente outro objeto", UTTERANCE_ID_INVALID_OBJECT)
                    }
                }
            }

            // Chamado quando ocorre um erro no reconhecimento.
            override fun onError(error: Int) {
                binding.speakAndSearchButton.text = initialButtonText
                if (error == SpeechRecognizer.ERROR_NO_MATCH || error == SpeechRecognizer.ERROR_SPEECH_TIMEOUT) {
                    speakOut("Não ouvi, por favor, tente novamente", UTTERANCE_ID_RETRY_PROMPT)
                } else {
                    Log.e("SpeechRecognizer", "Erro: $error")
                }
            }

            // Métodos da interface não utilizados, mas de declaração obrigatória.
            override fun onBeginningOfSpeech() {}
            override fun onRmsChanged(rmsdB: Float) {}
            override fun onBufferReceived(buffer: ByteArray?) {}
            override fun onEndOfSpeech() {}
            override fun onPartialResults(partialResults: Bundle?) {}
            override fun onEvent(eventType: Int, params: Bundle?) {}
        })
    }

    /**
     * Configura a ação de toque para o botão principal.
     */
    private fun setupButtonListener() {
        binding.speakAndSearchButton.setOnTouchListener { _, event ->
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    startSpeechToText()
                    true
                }
                else -> false
            }
        }
    }

    /**
     * Inicia a escuta de voz através do SpeechRecognizer.
     */
    private fun startSpeechToText() {
        speechRecognizer?.startListening(speechRecognizerIntent)
    }

    // --- MÉTODOS DA CÂMERA ---

    /**
     * Prepara e inicia o provedor da câmera.
     */
    private fun startCamera() {
        if (allPermissionsGranted()) {
            val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
            cameraProviderFuture.addListener({
                cameraProvider = cameraProviderFuture.get()
                bindCameraUseCases()
            }, ContextCompat.getMainExecutor(this))
        } else {
            Toast.makeText(this, "Permissões não concedidas.", Toast.LENGTH_SHORT).show()
            resetToInitialState()
        }
    }

    /**
     * Configura e conecta os casos de uso da câmera (Preview e ImageAnalysis).
     */
    private fun bindCameraUseCases() {
        val cameraProvider = cameraProvider ?: throw IllegalStateException("Falha ao iniciar a câmera.")
        val rotation = binding.viewFinder.display.rotation
        val cameraSelector = CameraSelector.Builder().requireLensFacing(CameraSelector.LENS_FACING_BACK).build()

        preview = Preview.Builder().setTargetAspectRatio(AspectRatio.RATIO_4_3).setTargetRotation(rotation).build()

        imageAnalyzer = ImageAnalysis.Builder()
            .setTargetAspectRatio(AspectRatio.RATIO_4_3)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setTargetRotation(rotation)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()

        imageAnalyzer?.setAnalyzer(cameraExecutor) { imageProxy ->
            if (frameCounter == Int.MAX_VALUE) frameCounter = 0
            frameCounter++
            if (frameCounter % 3 == 0) {
                val bitmapBuffer = Bitmap.createBitmap(imageProxy.width, imageProxy.height, Bitmap.Config.ARGB_8888)
                imageProxy.planes[0].buffer.rewind()
                bitmapBuffer.copyPixelsFromBuffer(imageProxy.planes[0].buffer)
                val matrix = Matrix().apply { postRotate(imageProxy.imageInfo.rotationDegrees.toFloat()) }
                val rotatedBitmap = Bitmap.createBitmap(bitmapBuffer, 0, 0, bitmapBuffer.width, bitmapBuffer.height, matrix, true)
                detector.detect(rotatedBitmap)
            }
            imageProxy.close()
        }

        cameraProvider.unbindAll()
        try {
            camera = cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalyzer)
            preview?.setSurfaceProvider(binding.viewFinder.surfaceProvider)
        } catch (exc: Exception) {
            Log.e(TAG, "Falha ao ligar os casos de uso da câmera", exc)
        }
    }

    // --- MÉTODOS DE CALLBACK (Respostas do Detector e do TTS) ---

    /**
     * Chamado pelo Detector.kt ao concluir a análise de uma imagem.
     */
    override fun onDetect(boundingBoxes: List<BoundingBox>, inferenceTime: Long) {
        runOnUiThread {
            val highConfidenceBoxes = boundingBoxes.filter { it.cnf >= CONFIDENCE_THRESHOLD }

            val targetOnlyBoxes = if (targetObject != null) {
                highConfidenceBoxes.filter { it.clsName.equals(targetObject, ignoreCase = true) }
            } else {
                emptyList()
            }

            binding.overlay.apply {
                setResults(targetOnlyBoxes)
                invalidate()
            }

            if (targetOnlyBoxes.isNotEmpty()) {
                if (!isObjectFoundAnnounced) {
                    speakOut("Objeto ${targetOnlyBoxes.first().clsName} encontrado!")
                    isObjectFoundAnnounced = true
                    stopNotFoundTimers()
                }
            } else {
                isObjectFoundAnnounced = false
            }
        }
    }

    /**
     * Chamado pelo Detector.kt quando NENHUM objeto é encontrado no frame.
     */
    override fun onEmptyDetect() {
        runOnUiThread {
            binding.overlay.setResults(emptyList())
            isObjectFoundAnnounced = false
        }
    }

    /**
     * Chamado quando o motor de Text-to-Speech (TTS) conclui sua inicialização.
     */
    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            val result = textToSpeech?.setLanguage(Locale("pt", "BR"))
            if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                Log.e("TTS", "A linguagem Português (Brasil) não é suportada.")
            } else {
                speakOut("Pressione a tela e diga o objeto que deseja encontrar")
            }
        } else {
            Log.e("TTS", "Falha na inicialização do TextToSpeech!")
        }
    }

    // --- MÉTODOS DE UTILIDADE E CONTROLE DE FLUXO ---

    /**
     * Define o que cada tarefa agendada (Runnable) fará quando executada.
     */
    private fun setupTimerRunnables() {
        initialTimeoutRunnable = Runnable {
            speakOut("Movimente o celular lentamente na possível direção em que o $targetObject possa estar.")
            timerHandler.postDelayed(recurringReminderRunnable, 20000)
        }

        recurringReminderRunnable = Runnable {
            speakOut("Continue movendo o celular lentamente.")
            // Passa a referência à própria tarefa para que ela se re-agende, criando um loop.
            timerHandler.postDelayed(recurringReminderRunnable, 20000)
        }
    }

    /**
     * Inicia o ciclo de timers de "objeto não encontrado".
     */
    private fun startNotFoundTimers() {
        stopNotFoundTimers()
        timerHandler.postDelayed(initialTimeoutRunnable, 10000)
    }

    /**
     * Para e remove todos os timers agendados da fila de execução.
     */
    private fun stopNotFoundTimers() {
        timerHandler.removeCallbacks(initialTimeoutRunnable)
        timerHandler.removeCallbacks(recurringReminderRunnable)
    }

    /**
     * Configura o listener para ser notificado quando o TTS termina de falar uma frase com ID.
     */
    private fun setupUtteranceListener() {
        textToSpeech?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onDone(utteranceId: String?) {
                if (utteranceId == UTTERANCE_ID_INVALID_OBJECT || utteranceId == UTTERANCE_ID_RETRY_PROMPT) {
                    runOnUiThread { startSpeechToText() }
                }
            }
            override fun onError(utteranceId: String?) {}
            override fun onStart(utteranceId: String?) {}
        })
    }

    /**
     * Função central para executar o Text-to-Speech.
     */
    private fun speakOut(text: String, utteranceId: String? = null) {
        textToSpeech?.speak(text, TextToSpeech.QUEUE_FLUSH, null, utteranceId)
    }

    /**
     * Reseta o aplicativo para o estado inicial (tela com o botão).
     */
    private fun resetToInitialState() {
        cameraProvider?.unbindAll()
        targetObject = null
        binding.speakAndSearchButton.visibility = View.VISIBLE
        binding.viewFinder.visibility = View.GONE
        binding.overlay.visibility = View.GONE
        speakOut("Pressione a tela e diga o objeto que deseja encontrar")
        stopNotFoundTimers()
    }

    /**
     * Sobrescreve o comportamento do botão "Voltar" do sistema Android.
     */
    override fun onBackPressed() {
        if (targetObject != null) {
            resetToInitialState()
        } else {
            super.onBackPressed()
        }
    }

    /**
     * Ativa uma vibração curta no dispositivo.
     */
    private fun vibrate() {
        val vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val vibratorManager = getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager
            vibratorManager.defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            vibrator.vibrate(VibrationEffect.createOneShot(150, VibrationEffect.DEFAULT_AMPLITUDE))
        } else {
            @Suppress("DEPRECATION")
            vibrator.vibrate(150)
        }
    }

    // --- MÉTODOS DE PERMISSÃO ---

    /**
     * Verifica se todas as permissões listadas em REQUIRED_PERMISSIONS foram concedidas.
     */
    private fun allPermissionsGranted() = REQUIRED_PERMISSIONS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }

    /**
     * Lida com o resultado do pop-up de pedido de permissões.
     */
    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { permissions ->
        if (!permissions.entries.all { it.value }) {
            Toast.makeText(this, "Permissões não concedidas pelo usuário.", Toast.LENGTH_SHORT).show()
        }
    }

    /**
     * 'companion object': Bloco para armazenar constantes e propriedades estáticas da classe.
     */
    companion object {
        private const val TAG = "Camera"
        private val REQUIRED_PERMISSIONS = arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO, Manifest.permission.VIBRATE)
        private const val UTTERANCE_ID_INVALID_OBJECT = "invalid_object_prompt"
        private const val UTTERANCE_ID_RETRY_PROMPT = "retry_speech_prompt"
        private const val CONFIDENCE_THRESHOLD = 0.70f
    }
}
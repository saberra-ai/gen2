package ai.gen2

import com.sun.jna.Library
import com.sun.jna.Native
import com.sun.jna.Structure
import java.util.concurrent.atomic.AtomicLong

@Structure.FieldOrder("code", "value")
internal class Result : Structure(), Structure.ByValue {
    @JvmField var code = 0
    @JvmField var value = 0L

    fun checked(): Long {
        if (code != 0) throw Gen2Exception(code)
        return value
    }
}

@Structure.FieldOrder("memory", "thermal", "powerSaving", "foreground", "paused")
class Signals : Structure(), Structure.ByValue {
    @JvmField var memory = 0
    @JvmField var thermal = 0
    @JvmField var powerSaving = 0
    @JvmField var foreground = 1
    @JvmField var paused = 0
}

class Gen2Exception(val code: Int) : RuntimeException("Gen2 status $code")
data class Event(val json: String, val done: Boolean)

private val api by lazy {
    check(Native.SIZE_T_SIZE == 8)
    Native.load("gen2_ffi", NativeApi::class.java, mapOf(Library.OPTION_STRING_ENCODING to "UTF-8"))
}

private fun input(s: String): String {
    require('\u0000' !in s)
    return s
}

enum class MediaMode(val code: Int) { ANSWER(0), TRANSCRIBE(1), SPEAK(2) }

class Session private constructor(handle: Long) : AutoCloseable {
    private val id = AtomicLong(handle)
    companion object {
        fun open(model: String, budgetMB: Long, context: Int, catalog: Boolean = false,
                 projector: String? = null): Session {
            check(api.gen2_abi_version() == 1 && api.gen2_v1_schema_version() == 1)
            require(budgetMB > 0 && context > 0)
            require(!catalog || projector == null)
            val result = if (projector != null)
                             api.gen2_v1_open_projector(input(model), input(projector), budgetMB, context)
                         else if (catalog) api.gen2_v1_open_catalog(input(model), budgetMB, context)
                         else api.gen2_v1_open(input(model), budgetMB, context)
            return Session(result.checked())
        }
    }

    override fun close() {
        val old = id.getAndSet(0)
        if (old != 0L) api.gen2_v1_close(old)
    }

    private fun read(fn: (Long, ByteArray, Long) -> Result, stream: Boolean = false): Event {
        var bytes = ByteArray(256)
        while (true) {
            val r = fn(id.get(), bytes, bytes.size.toLong())
            when {
                r.code == 4 -> bytes = ByteArray(Math.toIntExact(r.value))
                stream && r.code == 1 -> {
                    val wait = api.gen2_v1_wait(id.get(), 250)
                    if (wait.code != 1) wait.checked()
                }
                r.code == 0 || (stream && r.code in 2..3) ->
                    return Event(bytes.decodeToString(0, r.value.toInt() - 1), r.code == 3)
                else -> throw Gen2Exception(r.code)
            }
        }
    }

    fun explain() = read(api::gen2_v1_explain).json
    fun loadReport() = read(api::gen2_v1_load_report).json
    fun report() = read(api::gen2_v1_report).json
    fun explainAnalyze() = read(api::gen2_v1_explain_analyze).json
    fun load() { api.gen2_v1_load(id.get()).checked() }
    fun newSession() = Session(api.gen2_v1_new_session(id.get()).checked())
    fun update(sample: Signals) { api.gen2_v1_signals(id.get(), sample).checked() }
    fun prepareMessage(prompt: String) { api.gen2_v1_prepare_message(id.get(), input(prompt)).checked() }
    fun prepareOpening() { api.gen2_v1_prepare_opening(id.get()).checked() }
    fun preparation() = read(api::gen2_v1_preparation).json
    fun withdraw() { api.gen2_v1_withdraw(id.get()).checked() }

    fun start(prompt: String, tokens: Int, greedy: Boolean = false, lookupUs: Int = 0): Boolean {
        require(tokens > 0 && lookupUs >= 0)
        val result = if (greedy) api.gen2_v1_start_greedy(id.get(), input(prompt), tokens, lookupUs)
                     else api.gen2_v1_start(id.get(), input(prompt), tokens)
        return result.checked() != 0L
    }

    fun startMedia(tokens: Int, mode: MediaMode = MediaMode.ANSWER, prompt: String? = null,
                   image: String? = null, pcm: FloatArray? = null) {
        require(tokens > 0)
        api.gen2_v1_start_media(id.get(), prompt?.let(::input), image?.let(::input),
            pcm, pcm?.size?.toLong() ?: 0, mode.code, tokens).checked()
    }

    fun invocation() = api.gen2_v1_invocation(id.get()).checked()
    fun cancel(token: Long) { api.gen2_v1_cancel_invocation(id.get(), token).checked() }
    fun next() = read(api::gen2_v1_poll, true)
}

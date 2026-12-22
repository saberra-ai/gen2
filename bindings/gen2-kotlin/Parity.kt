import ai.gen2.*
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

fun main(args: Array<String>) {
    val media = args.size == 4
    Session.open(args[0], if (media) 6144 else 4096, 2048, projector = args.getOrNull(2)).use { model ->
        model.update(Signals().apply { memory = 1; thermal = 1 })
        try {
            model.newSession()
            error("expected idle")
        } catch (e: Gen2Exception) { check(e.code == 5) }
        println(model.explain())
        model.load()
        println(model.loadReport())
        model.newSession().use { chat ->
            model.close()
            if (media && args[1] == "--audio") {
                val data = File(args[3]).readBytes()
                require(data.size % 4 == 0)
                val pcm = FloatArray(data.size / 4)
                ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(pcm)
                chat.startMedia(32, MediaMode.TRANSCRIBE, pcm = pcm)
                drain(chat)
                chat.newSession().use { speech ->
                    speech.startMedia(128, MediaMode.SPEAK, prompt = "Good morning.")
                    drain(speech)
                }
                return
            }
            if (media) chat.startMedia(8, prompt = args[1], image = args[3])
            else {
                chat.prepareOpening()
                chat.withdraw()
                chat.start(args[1], 8, greedy = true)
            }
            drain(chat)
        }
    }
}

private fun drain(chat: Session) {
    check(chat.invocation() != 0L)
    do {
        val event = chat.next()
        println(event.json)
    } while (!event.done)
    println(chat.report())
    println(chat.explainAnalyze())
}

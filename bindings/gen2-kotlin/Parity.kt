import ai.gen2.*

fun main(args: Array<String>) {
    Session.open(args[0], 4096, 2048).use { model ->
        try {
            model.newSession()
            error("expected idle")
        } catch (e: Gen2Exception) { check(e.code == 5) }
        println(model.explain())
        model.load()
        println(model.loadReport())
        model.newSession().use { chat ->
            model.close()
            chat.start(args[1], 8, greedy = true)
            check(chat.invocation() != 0L)
            do {
                val event = chat.next()
                println(event.json)
            } while (!event.done)
            println(chat.report())
            println(chat.explainAnalyze())
        }
    }
}

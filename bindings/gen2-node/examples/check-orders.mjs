import { open } from 'gen2-node'

const chat = await open(process.env.PIO_TEST_MODEL, { budgetMb: 4096, context: 2048 })
try {
  const plan = await chat.explain()
  if (!plan.selected) throw new Error(JSON.stringify(plan.candidates))
  await chat.load()
  for (const reference of ['B-219', 'T-701', 'S-324', 'N-152', 'W-901']) {
    const prompt = `Return only the order reference from this note. "Please ship order ${reference} tomorrow."`
    const signal = AbortSignal.timeout(30_000)
    let reply = ''
    for await (const text of chat.stream(prompt, { tokens: 32, signal })) {
      reply += text
    }
    const { request_id, outcome } = (await chat.explainAnalyze()).report
    const accepted = outcome === 'Stop' && reply.trim() === reference
    console.log(JSON.stringify({ request_id, outcome, accepted }))
    if (!accepted) process.exitCode = 1
  }
} finally {
  await chat.close()
}

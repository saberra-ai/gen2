'use strict'

const assert = require('node:assert/strict')
const { setTimeout: delay } = require('node:timers/promises')
const { open } = require('gen2-node')

function now() {
  return Number(process.hrtime.bigint() / 1000n)
}

async function turn(chat, prompt, prepare) {
  const queued = now()
  let receipt = null
  if (prepare) {
    await chat.prepareMessage(prompt)
    while (!(receipt = await chat.preparation())) {
      await delay(1)
      if (now() - queued > 30_000_000) throw Error('Preparation timed out')
    }
  }
  const submitted = now()
  let first
  for await (const text of chat.stream(prompt, { tokens: 16 })) {
    if (text.trim() && first === undefined) first = now()
  }
  const finished = now()
  const report = await chat.report()
  assert.ok(first)
  assert.deepEqual((await chat.explainAnalyze()).report, report)
  return {
    receipt, prepare_us: prepare ? submitted - queued : 0,
    first_us: first - submitted, finish_us: finished - submitted,
    runtime_us: report.first_visible_us, reuse: report.kv_reuse,
    output: report.completion_tokens, outcome: report.outcome,
  }
}

async function main() {
  for (let batch = 0; batch < 6; batch++) {
    const chat = await open(process.env.PIO_TEST_MODEL)
    try {
      await chat.load()
      await turn(chat, 'Name a red fruit.', false)
      for (let index = 0; index < 10; index++) {
        const prompt = `List three fruits for guest number ${index + 1}.`
        const row = await turn(chat, prompt, (batch + index) % 2 === 0)
        console.log(JSON.stringify({ batch, index, ...row }))
      }
    } finally {
      await chat.close()
    }
  }
}

main().catch(error => { console.error(error); process.exitCode = 1 })

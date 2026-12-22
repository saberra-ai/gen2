import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { Gen2Error, open } from 'gen2-node'

assert.equal(process.env.GEN2_LIBRARY, undefined)
const missing = await open('missing.gguf')
try {
  assert.equal((await missing.explain()).selected, null)
  await assert.rejects(missing.load(), Gen2Error)
} finally {
  await missing.close()
}

if (process.env.PIO_TEST_MODEL) {
  const chat = await open(process.env.PIO_TEST_MODEL)
  try {
    await chat.load()
    const prompt = 'Return only the order reference from this note. "Please ship order B-219 tomorrow."'
    let reply = ''
    for await (const text of chat.stream(prompt, { tokens: 32, greedy: true })) reply += text
    assert.equal((await chat.report()).outcome, 'Stop')
    assert.equal(reply.trim(), 'B-219')
    console.log('Node bundled inference:', reply.trim())
  } finally {
    await chat.close()
  }
}

const absent = resolve('absent.so')
await assert.rejects(open('missing.gguf', { library: absent }), Gen2Error)
process.env.GEN2_LIBRARY = absent
await assert.rejects(open('missing.gguf'), Gen2Error)
await (await open('missing.gguf', { library: process.argv[2] })).close()
process.env.GEN2_LIBRARY = process.argv[2]
await (await open('missing.gguf')).close()

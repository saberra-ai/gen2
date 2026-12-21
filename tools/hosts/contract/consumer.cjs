'use strict'
const { open, Gen2Error } = require('../../../bindings/gen2-node')
const path = process.env.PIO_TEST_MODEL

async function check() {
  const limited = await open(path, { budgetMb: 1 })
  try {
    await limited.load()
    throw new Error('1 MiB load succeeded')
  } catch (error) {
    if (!(error instanceof Gen2Error)) throw error
    console.log(JSON.stringify({ failure_kind: error.failureKind, failure_code: error.failureCode }))
  } finally {
    await limited.close()
  }
  const chat = await open(path)
  try {
    console.log(JSON.stringify(await chat.explain()))
    await chat.load()
    const stream = chat.stream('List the first ten prime numbers.', { tokens: 4, greedy: true })
    for await (const _ of stream) {}
    console.log(JSON.stringify(await chat.report()))
  } finally {
    await chat.close()
  }
}

check().catch(error => { console.error(error); process.exitCode = 1 })

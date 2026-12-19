'use strict'

const { parentPort } = require('node:worker_threads')
const { setTimeout: delay } = require('node:timers/promises')
const native = require('./gen2.node')

let closed = false

function catalogValue(key, value) {
  if (value === undefined || (typeof value === 'number' && !Number.isSafeInteger(value))) {
    throw new TypeError('Catalog fields must be representable in JSON with safe integers')
  }
  return value
}

async function poll(drain) {
  if (drain) native.cancel()
  while (!closed) {
    const json = native.poll()
    if (json === null) {
      await delay(2)
      continue
    }
    const event = JSON.parse(json)
    if (!drain || 'finish' in event) return event
  }
}

parentPort.on('message', async ({ id, method, args }) => {
  try {
    let value
    if (method === 'poll' || method === 'drain') {
      value = await poll(method === 'drain')
    } else {
      if (method === 'open' && args[2]) args[1] = JSON.stringify(args[1], catalogValue)
      const result = native[method](...args)
      value = typeof result === 'string' ? JSON.parse(result) : result
    }
    parentPort.postMessage({ id, value })
  } catch ({ name, message, code }) {
    parentPort.postMessage({ id, error: { name, message, code } })
  } finally {
    if (method === 'close') {
      closed = true
      parentPort.close()
    }
  }
})

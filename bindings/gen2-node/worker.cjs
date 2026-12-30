'use strict'

const { parentPort } = require('node:worker_threads')
const { setTimeout: delay } = require('node:timers/promises')
const native = require('./gen2.node')

let closed = false

function catalogValue(key, value) {
  const input = this[key]
  if (input === undefined || (typeof input === 'number' && !Number.isSafeInteger(input))) {
    throw new TypeError('Catalog fields must be representable in JSON with safe integers')
  }
  if (input !== null && typeof input === 'object' &&
      !Array.isArray(input) && Object.getPrototypeOf(input) !== Object.prototype) {
    throw new TypeError('Expected plain objects and arrays in the catalog')
  }
  return value
}

function report(method, json) {
  if (json === null) return null
  const value = JSON.parse(json)
  if (method === 'preparation' && value.version === undefined) return value
  if (value.version !== 1) throw Object.assign(new Error('Unsupported Gen2 report version'), { code: -3 })
  return value
}

const finishes = new Set(['stop', 'length', 'tool_call', 'cancelled', 'content_filter'])

async function poll(drain, token) {
  if (drain && !native.cancel(token)) return
  while (!closed) {
    const result = native.poll()
    if (result === null) {
      await delay(2)
      continue
    }
    const event = JSON.parse(result.json)
    const tool = ['tool_start', 'tool_delta', 'tool_call'].some(k => event[k] && typeof event[k] === 'object')
    if (result.done ? !finishes.has(event.finish) || 'text' in event
      : (!tool && typeof event.text !== 'string') || 'finish' in event) {
      throw Object.assign(new Error('Invalid Gen2 stream event'), { code: -3 })
    }
    if (!drain || result.done) return event
  }
}

parentPort.on('message', async ({ id, method, args }) => {
  try {
    let value
    if (method === 'poll' || method === 'drain') {
      value = await poll(method === 'drain', args[0])
    } else {
      if (method === 'open' && args[2]) args[1] = JSON.stringify(args[1], catalogValue)
      if (method === 'load' && !report('explain', native.explain())) {
        throw Object.assign(new Error('Missing plan'), { code: -3 })
      }
      const result = native[method](...args)
      value = typeof result === 'string' ? report(method, result) : result
    }
    parentPort.postMessage({ id, value })
  } catch ({ name, message, code, details }) {
    parentPort.postMessage({ id, error: { name, message, code, details } })
  } finally {
    if (method === 'close') {
      closed = true
      parentPort.close()
    }
  }
})

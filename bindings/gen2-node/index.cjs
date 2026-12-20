'use strict'

const { addAbortListener } = require('node:events')
const { isAbsolute, join } = require('node:path')
const { Worker } = require('node:worker_threads')

const maxPending = 32

class Gen2Error extends Error {
  constructor(message, code) {
    super(message)
    this.name = 'Gen2Error'
    this.code = code
  }
}

function restoreError({ code, name, message }) {
  if (Number.isInteger(code)) return new Gen2Error(message, code)
  if (name === 'TypeError') return new TypeError(message)
  if (name === 'RangeError') return new RangeError(message)
  return new Error(message)
}

async function open(source, {
  library = process.env.GEN2_LIBRARY, budgetMb = 4096, context = 2048,
} = {}) {
  if (typeof library !== 'string' || !isAbsolute(library) || !library.isWellFormed()) {
    throw new TypeError('Pass an absolute library path or set GEN2_LIBRARY')
  }
  const catalog = typeof source !== 'string'
  if (!catalog && !source.isWellFormed()) throw new TypeError('Invalid path encoding')
  if (catalog && (!source || typeof source !== 'object' ||
      ![Object.prototype, null].includes(Object.getPrototypeOf(source)))) {
    throw new TypeError('Expected a model path or a plain catalog object')
  }

  const worker = new Worker(join(__dirname, 'worker.cjs'))
  const pending = new Map()
  let nextId = 0
  let stopped
  let closing
  let active = false
  let listener

  function stop(error) {
    stopped ??= error
    listener?.[Symbol.dispose]()
    for (const request of pending.values()) request.reject(error)
    pending.clear()
  }

  worker.on('message', ({ id, value, error }) => {
    const request = pending.get(id)
    if (!request) return
    pending.delete(id)
    if (error) request.reject(restoreError(error))
    else request.resolve(value)
  })
  worker.on('error', stop)
  const exited = new Promise(resolve => {
    worker.once('exit', code => {
      stop(new Error(`Gen2 worker exited with status ${code}`))
      resolve()
    })
  })

  async function call(method, ...args) {
    if (stopped && method !== 'close') throw stopped
    const limit = method === 'cancel' ? maxPending + 2 : method === 'withdraw' ? maxPending + 1 : maxPending
    if (pending.size >= limit && method !== 'poll' && method !== 'drain' && method !== 'close') {
      throw new Gen2Error('Too many outstanding calls', 6)
    }
    const id = nextId++
    worker.postMessage({ id, method, args })
    const request = Promise.withResolvers()
    pending.set(id, request)
    return request.promise
  }

  function close() {
    if (closing) return closing
    if (stopped) return exited
    stop(new Gen2Error('Conversation closed', -2))
    closing = call('close').finally(() => exited)
    return closing
  }

  async function* stream(prompt, { tokens = 128, signal, greedy = false, lookupBlockUs } = {}) {
    if (stopped) throw stopped
    if (active) throw new Gen2Error('Conversation already has an active stream', 6)
    if (typeof prompt !== 'string' || !prompt.isWellFormed()) throw new TypeError('Expected valid text')
    if (typeof greedy !== 'boolean') throw new TypeError('Expected greedy to be a boolean')
    if (lookupBlockUs !== undefined) {
      if (!greedy) throw new TypeError('lookupBlockUs requires greedy to be true')
      if (!Number.isInteger(lookupBlockUs) || lookupBlockUs < 1 || lookupBlockUs > 0xffffffff) {
        throw new RangeError('Expected lookupBlockUs to be a positive 32-bit integer')
      }
    }
    if (signal?.aborted) return
    active = true
    try {
      if (signal !== undefined) {
        listener = addAbortListener(signal, () => {
          call('cancel').catch(() => {})
        })
      }
      if (greedy) await call('startGreedy', prompt, tokens, lookupBlockUs ?? 0)
      else await call('start', prompt, tokens)
      while (true) {
        const event = await call('poll')
        if ('finish' in event) return
        let resumed = false
        try {
          yield event.text
          resumed = true
        } finally {
          if (!resumed && !stopped) await call('drain')
        }
      }
    } finally {
      listener?.[Symbol.dispose]()
      listener = undefined
      active = false
    }
  }

  try {
    await call('open', library, source, catalog, budgetMb, context)
  } catch (error) {
    await worker.terminate()
    throw error
  }

  return {
    explain: () => call('explain'),
    load: () => call('load'),
    loadReport: () => call('loadReport'),
    report: () => call('report'),
    explainAnalyze: () => call('explainAnalyze'),
    prepareOpening: () => call('prepareOpening'),
    prepareMessage: async prompt => {
      if (typeof prompt !== 'string' || !prompt.isWellFormed()) throw new TypeError('Expected valid text')
      await call('prepareMessage', prompt)
    },
    preparation: () => call('preparation'),
    withdraw: () => call('withdraw'),
    cancel: () => call('cancel'),
    signals: async ({
      memory = 0, thermal = 0, powerSaving = false, foreground = true, paused = false,
    } = {}) => call('signals', memory, thermal, powerSaving, foreground, paused),
    stream,
    close,
  }
}

module.exports = { open, Gen2Error }

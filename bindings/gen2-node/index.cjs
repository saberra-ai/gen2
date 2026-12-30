'use strict'

const { addAbortListener } = require('node:events')
const { isAbsolute, join } = require('node:path')
const { Worker } = require('node:worker_threads')

const bundledLibrary = join(__dirname, process.platform === 'darwin' ? 'libgen2_ffi.dylib' : 'libgen2_ffi.so')
const maxPending = 32

const failureKinds = new Set([
  'invalid_request', 'unsupported', 'resource_limit', 'busy', 'deadline_exceeded',
  'load_cancelled', 'load_failed', 'backend_capacity', 'generation_failed',
  'validation_rejected', 'conflict', 'storage_failed', 'other',
])

class Gen2Error extends Error {
  constructor(message, code, details = null) {
    super(message)
    this.name = 'Gen2Error'
    this.code = code
    this.details = details
    this.failureCode = details?.failure_code ?? null
    this.failureKind = code === 6 ? 'busy'
      : failureKinds.has(details?.failure_kind) ? details.failure_kind : 'other'
  }
}

function restoreError({ code, name, message, details }) {
  if (Number.isInteger(code)) {
    let record
    if (details) {
      try { record = JSON.parse(details) } catch {}
    }
    return new Gen2Error(message, code, record?.version === 1 && record.status === code ? record : null)
  }
  if (name === 'TypeError') return new TypeError(message)
  if (name === 'RangeError') return new RangeError(message)
  return new Error(message)
}

async function open(source, {
  library = process.env.GEN2_LIBRARY ?? bundledLibrary, budgetMb = 4096, context = 2048,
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

  return conversation(library, source, catalog, budgetMb, context)
}

async function connect(config, { library = process.env.GEN2_LIBRARY ?? bundledLibrary } = {}) {
  if (typeof library !== 'string' || !isAbsolute(library) || !library.isWellFormed()) {
    throw new TypeError('Pass an absolute library path or set GEN2_LIBRARY')
  }
  return conversation(library, JSON.stringify(config), false, 1, 1, true)
}

async function conversation(library, source, catalog, budgetMb, context, remote = false) {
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

  async function* events(prompt, { tokens = 128, signal, greedy = false, lookupBlockUs } = {}, cloud = false) {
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
      let token
      let aborted = false
      let started = false
      if (signal !== undefined) {
        listener = addAbortListener(signal, () => {
          aborted = true
          if (started) call('cancel', token).catch(() => {})
        })
      }
      token = cloud ? await call('startCloud', prompt, tokens) : greedy
        ? await call('startGreedy', prompt, tokens, lookupBlockUs ?? 0)
        : await call('start', prompt, tokens)
      started = true
      if (aborted) await call('cancel', token)
      while (true) {
        const event = await call('poll')
        if ('finish' in event) {
          if (cloud) yield event
          return
        }
        let resumed = false
        try {
          yield cloud ? event : event.text
          resumed = true
        } finally {
          if (!resumed && !stopped) await call('drain', token)
        }
      }
    } finally {
      listener?.[Symbol.dispose]()
      listener = undefined
      active = false
    }
  }

  let handle
  try {
    handle = await call(remote ? 'connect' : 'open', library, source, catalog, budgetMb, context)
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
    newSession: async () => {
      if (stopped) throw stopped
      return conversation(library, handle, false, budgetMb, context)
    },
    invocation: () => call('invocation'),
    cancel: token => token === null ? Promise.resolve(false) : call('cancel', token),
    signals: async ({
      memory = 0, thermal = 0, powerSaving = false, foreground = true, paused = false,
    } = {}) => call('signals', memory, thermal, powerSaving, foreground, paused),
    stream: (prompt, options) => events(prompt, options),
    cloudEvents: (request, options) => events(JSON.stringify(request), options, true),
    close,
  }
}

module.exports = { open, connect, Gen2Error }

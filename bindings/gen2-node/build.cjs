'use strict'

const { execFileSync } = require('node:child_process')
const { existsSync } = require('node:fs')
const { dirname, join } = require('node:path')

const headers = process.env.NODE_INCLUDE_DIR || join(dirname(process.execPath), '..', 'include', 'node')
if (!existsSync(join(headers, 'node_api.h'))) {
  throw new Error('Set NODE_INCLUDE_DIR to the directory containing node_api.h')
}
const link = process.platform === 'darwin'
  ? ['-bundle', '-undefined', 'dynamic_lookup']
  : ['-shared', '-ldl']
execFileSync(process.env.CC || 'cc', [
  '-std=c11', '-Wall', '-Wextra', '-Werror', '-O2', '-fPIC', '-I', headers,
  '-I', '../gen2-ffi/include', 'bridge.c', '-o', 'gen2.node', ...link,
], { cwd: __dirname, stdio: 'inherit' })

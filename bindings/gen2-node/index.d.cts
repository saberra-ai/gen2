export class Gen2Error extends Error {
  constructor(message: string, code: number)
  readonly code: number
}

type CatalogModel = { id: string, path: string, sha256?: string } & (
  | { quality?: number, quality_by_context?: never }
  | { quality?: never, quality_by_context: readonly { context: number, score: number }[] }
)

export interface Catalog {
  models: readonly CatalogModel[]
  min_quality?: number
  gpu_layers?: number
  fallback?: readonly ('cpu' | 'smaller_model' | {
    reduce_context: { prompt_tokens: number, output_tokens: number }
  })[]
}

export interface Plan {
  version: number
  selected: string | null
  requirements: { context: number | null, [key: string]: unknown }
  candidates: {
    id: string
    quality: number | null
    reasons: string[]
    admission: { snapshot: { memory: { total_mb: number } } } | null
    [key: string]: unknown
  }[]
  [key: string]: unknown
}

export interface LoadTrace {
  id: number
  attempts: {
    attempt: number
    status: string
    action: string | null
    explanation: Plan
  }[]
  commits: { attempt: number, elapsed_us: number, admission: unknown }[]
}

export interface LoadReport extends LoadTrace {
  version: number
  failure_code: string | null
}

export interface ExecutionReport {
  version: number
  request_id: number
  outcome: string
  elapsed_us: number
  queue_delay_us: number | null
  first_visible_us: number | null
  prompt_tokens: number | null
  completion_tokens: number | null
  kv_reuse?: string | Record<string, number> | null
  [key: string]: unknown
}

export interface ExecutionAnalysis {
  version: number
  report: ExecutionReport
  load: LoadTrace | null
  failure_code: string | null
  [key: string]: unknown
}

export interface Conversation {
  explain(): Promise<Plan>
  load(): Promise<void>
  loadReport(): Promise<LoadReport | null>
  report(): Promise<ExecutionReport | null>
  explainAnalyze(): Promise<ExecutionAnalysis | null>
  prepareOpening(): Promise<void>
  prepareMessage(prompt: string): Promise<void>
  preparation(): Promise<{ status: string, tokens: number, bytes: number } | null>
  withdraw(): Promise<boolean>
  signals(sample?: {
    memory?: 0 | 1 | 2 | 3 | 4
    thermal?: 0 | 1 | 2 | 3 | 4
    foreground?: boolean
    powerSaving?: boolean
    paused?: boolean
  }): Promise<void>
  stream(prompt: string, options?: { tokens?: number, signal?: AbortSignal }): AsyncGenerator<string, void>
  cancel(): Promise<boolean>
  close(): Promise<void>
}

export function open(source: string | Catalog, options?: {
  library?: string
  budgetMb?: number
  context?: number
}): Promise<Conversation>

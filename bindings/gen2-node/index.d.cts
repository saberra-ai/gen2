export type FailureKind =
  | 'invalid_request' | 'unsupported' | 'resource_limit' | 'busy' | 'deadline_exceeded'
  | 'load_cancelled' | 'load_failed' | 'backend_capacity' | 'generation_failed'
  | 'validation_rejected' | 'conflict' | 'storage_failed' | 'other'

export interface FailureDetails {
  version: 1
  status: number
  failure_kind: string
  failure_code: string | null
  reasons: string[]
  [key: string]: unknown
}

export class Gen2Error extends Error {
  constructor(message: string, code: number)
  readonly code: number
  readonly failureKind: FailureKind
  readonly failureCode: string | null
  readonly details: FailureDetails | null
}

type ColdCosts = {
  first_visible_us: number
  per_token_us: number
  energy_microjoules?: number
}

type ContextScores = readonly { context: number, score: number, cold_costs?: ColdCosts }[]

type CatalogModel = {
  id: string
  path: string
  sha256?: string
  cold_costs?: ColdCosts
  workloads?: readonly {
    workload_id: string
    quality_by_context: ContextScores
    cold_costs?: ColdCosts
  }[]
} & (
  | { quality?: number, quality_by_context?: never }
  | { quality?: never, quality_by_context: ContextScores }
)

export interface Catalog {
  version?: 1
  models: readonly CatalogModel[]
  index?: { directory: string, sha256: string }
  workload_id?: string
  min_quality?: number
  expected_output_tokens?: number
  first_visible_target_ms?: number
  completion_target_ms?: number
  gpu_layers?: number
  prefill_policy?: 'responsive' | 'first_text' | 'interruptible' | 'graph_checkpoints'
  fallback?: readonly ('cpu' | 'smaller_model' | {
    reduce_context: { prompt_tokens: number, output_tokens: number }
  })[]
}

type Duration = { secs: number, nanos: number }

export interface CompletionRanking {
  target: Duration
  estimates: Record<string, 'Unknown' | { Linear: Duration } | { MeasuredP95: Duration }>
}

export interface Plan {
  version: number
  selected: string | null
  requirements: {
    task?: "Assistant" | { Workload: string }
    context: number | null
    expected_output_tokens: number | null
    first_visible_target: Duration | null
    [key: string]: unknown
  }
  completion?: CompletionRanking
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
  commits: {
    attempt: number
    elapsed_us: number
    admission: unknown
    completion?: CompletionRanking
  }[]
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
  schedule: {
    prefill_policy: 'Responsive' | 'FirstText' | 'Interruptible' | 'GraphCheckpoints' | 'Throughput'
    delivery?: 'Complete' | 'Stream'
    prefill_fallback?: string
    adaptive_prefill_limit: number | null
    prompt_lookup?: string
    lookup_block_budget_us?: number
    [key: string]: unknown
  } | null
  prefill?: { fallback?: string, [key: string]: unknown } | null
  decode?: {
    draft?: {
      blocks: number
      proposed: number
      verified: number
      accepted: number
      lookup?: { overruns: number, proposal_limit: number }
      [key: string]: unknown
    }
    [key: string]: unknown
  }
  load: LoadTrace | null
  failure_code: string | null
  [key: string]: unknown
}

export type StreamOptions = { tokens?: number, signal?: AbortSignal } & (
  | { greedy?: boolean, lookupBlockUs?: never }
  | { greedy: true, lookupBlockUs?: number }
)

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
  cloudEvents(request: CloudRequest, options?: { tokens?: number, signal?: AbortSignal }): AsyncGenerator<CloudEvent, void>
  stream(prompt: string, options?: StreamOptions): AsyncGenerator<string, void>
  newSession(): Promise<Conversation>
  invocation(): Promise<bigint | null>
  cancel(token?: bigint | null): Promise<boolean>
  close(): Promise<void>
}

export function open(source: string | Catalog, options?: {
  library?: string
  budgetMb?: number
  context?: number
}): Promise<Conversation>

export interface CloudEndpoint {
  provider: 'openai' | 'responses' | 'anthropic' | 'gemini'
  base_url: string
  model: string
  api_key?: string
  options?: {
    effort?: 'low' | 'medium' | 'high'
    native_schema?: boolean
    include_usage?: boolean
    completion_tokens?: boolean
    retries?: number
    timeout_ms?: number
  }
}

export interface CloudRequest {
  allow_prompt_on_capacity?: CloudEndpoint
  prompt?: string
  system?: string
  tools?: { name: string, description: string, input_schema: object }[]
  tool_choice?: string
  results?: { id: string, result: string }[]
  schema?: object
  pricing?: { input: number, output: number }
}

export type CloudEvent =
  | { text: string }
  | { tool_start: { id: string, name: string } }
  | { tool_delta: { id: string, delta: string } }
  | { tool_call: { id: string, name: string, arguments: object } }
  | { finish: string, route?: "local" | "cloud", fallback_reason?: string, usage?: { input_tokens: number, output_tokens: number }, estimated_cost_usd?: number }

export function connect(config: CloudEndpoint, options?: { library?: string }): Promise<Conversation>

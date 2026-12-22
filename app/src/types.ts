export type Risk = 'Low' | 'Moderate' | 'High' | 'Critical'

export interface MaterialProperties {
  dn_dT: number
  alpha: number
}

export interface Meta {
  materials: string[]
  environments: string[]
  instruments: string[]
  thermal_effects: string[]
  material_properties: Record<string, MaterialProperties>
  environment_delta_t: Record<string, number>
  provider: string
  agent_ready: boolean
  cloud_advisor_enabled: boolean
}

export interface SimulationResult {
  material: string
  environment: string
  delta_T: number
  delta_n: number
  strain: number
  risk: Risk
  recommended_strategy_hint: string
}

export interface ToolCall {
  name: string
  input: Record<string, unknown>
  result: Record<string, unknown>
}

export interface AdviceResult {
  answer: string
  tool_calls: ToolCall[]
}

export interface AdviseRequest {
  instrument: string
  material: string
  environment: string
  thermal_effect: string
  additional_context: string
}

export interface StoredMessage {
  role: 'user' | 'assistant'
  text: string
}

export interface ChatResult {
  answer: string
  tool_calls: ToolCall[]
  memories_used: number
}

export const nguDefaults = {
  ngu_continue_prob: 0.95,
  ngu_threshold: 0.5,
  ngu_max_rounds: 8,
  ngu_max_age: 4,
  ngu_token_budget: 16384,
}
export type NGUSettings = Partial<typeof nguDefaults>

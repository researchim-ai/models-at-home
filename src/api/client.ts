import { systemApi } from './endpoints/system'
import { trainingApi } from './endpoints/training'
import { pipelinesApi } from './endpoints/pipelines'
import { modelsApi } from './endpoints/models'
import { datasetsApi } from './endpoints/datasets'
import { chatApi } from './endpoints/chat'
import { agentApi } from './endpoints/agent'
import { vlmApi } from './endpoints/vlm'
import { vlaApi } from './endpoints/vla'
import { diffusionApi } from './endpoints/diffusion'
import { worldModelsApi } from './endpoints/worldModels'
import { environmentsApi } from './endpoints/environments'
import { benchmarksApi } from './endpoints/benchmarks'
import { labApi } from './endpoints/lab'
import { blueprintsApi } from './endpoints/blueprints'
import { notebooksApi } from './endpoints/notebooks'
import { studyApi } from './endpoints/study'

export { createMetricsWebSocket, createChatStream, createAgentChatStream } from './streams'

// Stable entry point for existing pages. Domain modules depend only on transport and types.
export const api = {
  ...systemApi,
  ...trainingApi,
  ...pipelinesApi,
  ...modelsApi,
  ...datasetsApi,
  ...chatApi,
  ...agentApi,
  ...vlmApi,
  ...vlaApi,
  ...diffusionApi,
  ...worldModelsApi,
  ...environmentsApi,
  ...benchmarksApi,
  ...labApi,
  ...blueprintsApi,
  ...notebooksApi,
  ...studyApi,
}

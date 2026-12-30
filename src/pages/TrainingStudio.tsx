import { AgentLab } from '@/features/training/AgentLab'
import { SelectionTab } from '@/features/llm/SelectionTab'
import type {SelectionConfig} from '@/api/endpoints/selection'
import { DistillationTab, type Draft } from '@/features/llm/DistillationTab'
import { useTrainingStore } from '@/stores/trainingStore'
import { AlgorithmPlayground } from '@/features/training/AlgorithmPlayground'
import { TextLesson } from '@/features/training/ContextLesson'
import { WorkspaceIntro } from '@/components/layout/WorkspaceIntro'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs'
import { ConfigSidebar } from '@/features/llm/ConfigSidebar'
import { WorkflowBuilder, initialWorkflow } from '@/features/llm/WorkflowBuilder'
import { FlaskConical, Zap, Workflow } from 'lucide-react'
import { QuickStart, type QuickDraft } from '@/features/llm/QuickStart'
import { LaunchTab } from '@/features/llm/LaunchTab'
import { MonitoringTab } from '@/features/llm/MonitoringTab'
import { ChatTab } from '@/features/llm/ChatTab'
import { HistoryTab } from '@/features/llm/HistoryTab'
import { DataTab } from '@/features/llm/DataTab'
import { ModelsTab } from '@/features/llm/ModelsTab'
import { DocsTab } from '@/features/llm/DocsTab'

export function AgentTraining() {
  return <Studio agents/>
}

export function TrainingStudio() {
  return <Studio agents={false}/>
}

function Studio({agents}: {agents:boolean}) {
  const { t, i18n } = useTranslation()
  const [draft,setDraft] = useState<Draft>({})
  const [selection,setSelection] = useState<Partial<SelectionConfig>>({})
  const current = useTrainingStore(s=>s.config.grpo_algorithm)
  const [activeTab, setActiveTab] = useState(agents?'lab':'launch')

  const [quick, setQuick] = useState(false)
  const [pipeline,setPipeline] = useState(false)
  const [workflow,setWorkflow] = useState(initialWorkflow)
  const [selected,setSelected] = useState('')
  const config = useTrainingStore(s=>s.config)
  const setRun = useTrainingStore(s=>s.setActiveRunId)
  function openPipeline(){
    if(!workflow.model_path) setWorkflow(d=>({...d,model_path:shortRun.model || config.base_model_path || config.model_path || ''}))
    setPipeline(true)
    setQuick(false)
    setActiveTab('launch')
  }
  const [shortRun, setShortRun] = useState<QuickDraft>({recipe:'chat', paths:{}, steps:20, gpu:null})
  const ru = i18n.language.startsWith('ru')
  function changeMode(value:boolean) {
    setPipeline(false)
    setQuick(value)
    if (!['launch','monitoring','history','models','chat'].includes(activeTab)) setActiveTab('launch')
  }
  const modes = !agents && <div className="quick-modes" role="group" aria-label={ru?'Режим работы':'Workspace mode'}>
    <button type="button" aria-pressed={quick} onClick={()=>changeMode(true)}><Zap size={15}/>{ru?'Быстрый старт':'Quick start'}</button>
    <button type="button" aria-pressed={pipeline} onClick={openPipeline}><Workflow size={15}/>{ru?'Пайплайн':'Pipeline'}</button>
    <button type="button" aria-pressed={!quick && !pipeline} onClick={()=>changeMode(false)}><FlaskConical size={15}/>{ru?'Исследование':'Research'}</button>
  </div>

  return (
    <div className="studio-workspace flex h-full">
      {!pipeline && !quick && activeTab !== 'distillation' && activeTab !== 'selection' && <ConfigSidebar />}
      <div className="studio-workspace-main min-w-0 flex-1 p-6 overflow-auto">
        {activeTab !== 'lab' && <WorkspaceIntro space="training" actions={modes} />}
        {pipeline ? <WorkflowBuilder draft={workflow} edit={setWorkflow} selected={selected} select={setSelected}
          monitor={id=>{setRun(id);changeMode(true);setActiveTab('monitoring')}} /> : <>
        {!quick && activeTab !== 'distillation' && activeTab !== 'selection' && activeTab !== 'lab' && <TextLesson/>}
        <Tabs value={activeTab} onValueChange={setActiveTab}>
          <TabsList className="flex-wrap">
            {agents && <TabsTrigger value="lab">{t('nav.agentTraining')}</TabsTrigger>}
            <TabsTrigger value="launch">{t('tabs.launch')}</TabsTrigger>
            {!quick && <TabsTrigger value="selection">{i18n.language.startsWith('ru')?'Отбор данных':'Data selection'}</TabsTrigger>}
            {!quick && <TabsTrigger value="distillation">{i18n.language.startsWith('ru')?'Дистилляция':'Distillation'}</TabsTrigger>}
            <TabsTrigger value="monitoring">{t('tabs.monitoring')}</TabsTrigger>
            <TabsTrigger value="chat">{t('tabs.chat')}</TabsTrigger>
            <TabsTrigger value="history">{t('tabs.history')}</TabsTrigger>
            {!quick && <TabsTrigger value="data">{t('tabs.data')}</TabsTrigger>}
            <TabsTrigger value="models">{t('tabs.models')}</TabsTrigger>
            {!quick && <TabsTrigger value="docs">{t('tabs.docs')}</TabsTrigger>}
            {!quick && <TabsTrigger value="playground">Playground</TabsTrigger>}
          </TabsList>
          <TabsContent value="playground"><AlgorithmPlayground current={current}/></TabsContent>

          {agents && <TabsContent value="lab"><AgentLab onNavigate={setActiveTab}/></TabsContent>}
          <TabsContent value="launch">{quick
            ? <QuickStart draft={shortRun} setDraft={setShortRun} navigate={setActiveTab} research={()=>changeMode(false)}/>
            : <LaunchTab onNavigate={setActiveTab} />}</TabsContent>
          <TabsContent value="selection"><SelectionTab draft={selection} setDraft={setSelection} launch={()=>setActiveTab('launch')}/></TabsContent>
          <TabsContent value="distillation"><DistillationTab draft={draft} setDraft={setDraft} monitor={()=>setActiveTab('monitoring')} /></TabsContent>
          <TabsContent value="monitoring"><MonitoringTab /></TabsContent>
          <TabsContent value="chat"><ChatTab /></TabsContent>
          <TabsContent value="history"><HistoryTab onNavigate={setActiveTab} /></TabsContent>
          <TabsContent value="data"><DataTab /></TabsContent>
          <TabsContent value="models"><ModelsTab
            onBase={quick ? model=>setShortRun(prev=>({...prev,model})) : undefined}
            onNavigate={tab=>setActiveTab(agents && tab==='launch' ? 'lab' : tab)} /></TabsContent>
          <TabsContent value="docs"><DocsTab /></TabsContent>
        </Tabs>
        </>}
      </div>
    </div>
  )
}

export { ChatTab } from '@/features/llm/ChatTab'

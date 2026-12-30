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

  return (
    <div className="studio-workspace flex h-full">
      {activeTab !== 'distillation' && activeTab !== 'selection' && <ConfigSidebar />}
      <div className="studio-workspace-main min-w-0 flex-1 p-6 overflow-auto">
        {activeTab !== 'lab' && <WorkspaceIntro space="training" />}
        {activeTab !== 'distillation' && activeTab !== 'selection' && activeTab !== 'lab' && <TextLesson/>}
        <Tabs value={activeTab} onValueChange={setActiveTab}>
          <TabsList className="flex-wrap">
            {agents && <TabsTrigger value="lab">{t('nav.agentTraining')}</TabsTrigger>}
            <TabsTrigger value="launch">{t('tabs.launch')}</TabsTrigger>
            <TabsTrigger value="selection">{i18n.language.startsWith('ru')?'Отбор данных':'Data selection'}</TabsTrigger>
            <TabsTrigger value="distillation">{i18n.language.startsWith('ru')?'Дистилляция':'Distillation'}</TabsTrigger>
            <TabsTrigger value="monitoring">{t('tabs.monitoring')}</TabsTrigger>
            <TabsTrigger value="chat">{t('tabs.chat')}</TabsTrigger>
            <TabsTrigger value="history">{t('tabs.history')}</TabsTrigger>
            <TabsTrigger value="data">{t('tabs.data')}</TabsTrigger>
            <TabsTrigger value="models">{t('tabs.models')}</TabsTrigger>
            <TabsTrigger value="docs">{t('tabs.docs')}</TabsTrigger>
            <TabsTrigger value="playground">Playground</TabsTrigger>
          </TabsList>
          <TabsContent value="playground"><AlgorithmPlayground current={current}/></TabsContent>

          {agents && <TabsContent value="lab"><AgentLab onNavigate={setActiveTab}/></TabsContent>}
          <TabsContent value="launch"><LaunchTab onNavigate={setActiveTab} /></TabsContent>
          <TabsContent value="selection"><SelectionTab draft={selection} setDraft={setSelection} launch={()=>setActiveTab('launch')}/></TabsContent>
          <TabsContent value="distillation"><DistillationTab draft={draft} setDraft={setDraft} monitor={()=>setActiveTab('monitoring')} /></TabsContent>
          <TabsContent value="monitoring"><MonitoringTab /></TabsContent>
          <TabsContent value="chat"><ChatTab /></TabsContent>
          <TabsContent value="history"><HistoryTab onNavigate={setActiveTab} /></TabsContent>
          <TabsContent value="data"><DataTab /></TabsContent>
          <TabsContent value="models"><ModelsTab onNavigate={tab=>setActiveTab(agents && tab==='launch' ? 'lab' : tab)} /></TabsContent>
          <TabsContent value="docs"><DocsTab /></TabsContent>
        </Tabs>
      </div>
    </div>
  )
}

export { ChatTab } from '@/features/llm/ChatTab'

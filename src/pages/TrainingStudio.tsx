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

export function TrainingStudio() {
  const { t } = useTranslation()
  const [activeTab, setActiveTab] = useState('launch')

  return (
    <div className="studio-workspace flex h-full">
      <ConfigSidebar />
      <div className="studio-workspace-main min-w-0 flex-1 p-6 overflow-auto">
        <WorkspaceIntro space="training" />
        <Tabs value={activeTab} onValueChange={setActiveTab}>
          <TabsList>
            <TabsTrigger value="launch">{t('tabs.launch')}</TabsTrigger>
            <TabsTrigger value="monitoring">{t('tabs.monitoring')}</TabsTrigger>
            <TabsTrigger value="chat">{t('tabs.chat')}</TabsTrigger>
            <TabsTrigger value="history">{t('tabs.history')}</TabsTrigger>
            <TabsTrigger value="data">{t('tabs.data')}</TabsTrigger>
            <TabsTrigger value="models">{t('tabs.models')}</TabsTrigger>
            <TabsTrigger value="docs">{t('tabs.docs')}</TabsTrigger>
          </TabsList>

          <TabsContent value="launch"><LaunchTab onNavigate={setActiveTab} /></TabsContent>
          <TabsContent value="monitoring"><MonitoringTab /></TabsContent>
          <TabsContent value="chat"><ChatTab /></TabsContent>
          <TabsContent value="history"><HistoryTab onNavigate={setActiveTab} /></TabsContent>
          <TabsContent value="data"><DataTab /></TabsContent>
          <TabsContent value="models"><ModelsTab onNavigate={setActiveTab} /></TabsContent>
          <TabsContent value="docs"><DocsTab /></TabsContent>
        </Tabs>
      </div>
    </div>
  )
}

export { ChatTab } from '@/features/llm/ChatTab'

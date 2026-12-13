import {PageHeader} from '@/components/layout/PageHeader'
import {useState} from 'react'
import {useTranslation} from 'react-i18next'
import {Cable} from 'lucide-react'
import {Tabs,TabsList,TabsTrigger,TabsContent} from '@/components/ui/tabs'
import {AgentDataLab} from '@/components/environments/AgentDataLab'
import {DatasetLibrary} from '@/components/environments/DatasetLibrary'
import {SimulationEnvironments} from './SimulationEnvironments'
export function Environments(){
 const [tab,setTab]=useState('data'),[taskRun,setTaskRun]=useState('')
 const {i18n}=useTranslation(),ru=i18n.language.startsWith('ru')
 return <div className="studio-page h-full overflow-auto p-4 md:p-6 space-y-5"><PageHeader icon={Cable} title={ru?'Среды и данные для обучения':'Training environments & data'} description={ru?'Генерируйте траектории, просматривайте данные и собирайте датасеты для LLM, VLM, VLA и world models.':'Generate trajectories, inspect records and combine datasets for LLMs, VLMs, VLA and world models.'}/><Tabs value={tab} onValueChange={setTab}><TabsList className="flex-wrap h-auto"><TabsTrigger value="generation">{ru?'Генерация в environments':'Generate in environments'}</TabsTrigger><TabsTrigger value="data">{ru?'Агенты, LLM и VLM':'Agents, LLM & VLM'}</TabsTrigger><TabsTrigger value="library">{ru?'Библиотека и сборка':'Library & combine'}</TabsTrigger><TabsTrigger value="simulation">{ru?'Симуляторы · VLA / World':'Simulators · VLA / World'}</TabsTrigger></TabsList><TabsContent value="generation"><AgentDataLab key={'generation-'+taskRun} startMode="generate" taskRun={taskRun}/></TabsContent><TabsContent value="data"><AgentDataLab/></TabsContent><TabsContent value="library"><DatasetLibrary onGenerateTasks={run=>{setTaskRun(run);setTab('generation')}}/></TabsContent><TabsContent value="simulation"><SimulationEnvironments/></TabsContent></Tabs></div>
}

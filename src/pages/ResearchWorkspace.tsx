import {PageHeader} from '@/components/layout/PageHeader'
import {useTranslation} from 'react-i18next'
import type {LabView} from '@/api/lab-types'
import {Evaluation} from '@/components/lab/Evaluation'
import {Experiments} from '@/components/lab/Experiments'
import {Models} from '@/components/lab/Models'
import {Data} from '@/components/lab/Data'
import {Jobs} from '@/components/lab/Jobs'
import {Interpretability} from '@/components/lab/Interpretability'
const titles:Record<LabView,[string,string]>={evaluation:['Оценка моделей','Evaluation Lab'],experiments:['Эксперименты','Experiments'],models:['Модели и checkpoints','Models & checkpoints'],data:['Качество и версии данных','Data Studio'],jobs:['Задачи и ресурсы','Jobs & resources'],interpretability:['Интерпретируемость','Interpretability Lab']}
const screens={evaluation:Evaluation,experiments:Experiments,models:Models,data:Data,jobs:Jobs,interpretability:Interpretability}
export function ResearchWorkspace({view}:{view:LabView}){const {i18n}=useTranslation(),Screen=screens[view];return <div className="studio-page h-full overflow-auto p-4 md:p-6 space-y-5"><PageHeader title={titles[view][i18n.language.startsWith('ru')?0:1]} /><Screen/></div>}

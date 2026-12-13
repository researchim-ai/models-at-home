import {render,screen,fireEvent,waitFor} from '@testing-library/react'
import {QueryClient,QueryClientProvider} from '@tanstack/react-query'
import {afterEach,beforeEach,it,expect,vi} from 'vitest'
import {TraceViewer} from '@/components/benchmarking/TraceViewer'
import {api} from '@/api/client'
import i18n from '@/i18n'
let client:QueryClient
beforeEach(async()=>{await i18n.changeLanguage('en');client=new QueryClient({defaultOptions:{queries:{retry:false}}})})
afterEach(()=>{client.clear();vi.restoreAllMocks()})
it('loads a retained full record, live generation and real performance and forwards grading filters',async()=>{
 vi.spyOn(api,'benchmarkTraces').mockResolvedValue({rows:[{offset:0,event:'generated',task:'gsm8k',benchmark:'gsm8k',timestamp:1,doc_id:0}],next_cursor:200,has_more:true,meta:{enabled:true,count:1,bytes:200,truncated:false,stats:{generated_tokens:7,mean_ttft_seconds:.12,generation_tokens_per_second:5}},live:{task:'gsm8k',preview_truncated:false,ttft_seconds:.12,elapsed_seconds:1,status:'generating',benchmark:'gsm8k',doc_id:0,generated_tokens:7,output:'working through the problem'}})
 vi.spyOn(api,'benchmarkTraceRecord').mockResolvedValue({offset:0,doc_id:0,event:'generated',task:'gsm8k',benchmark:'gsm8k',timestamp:1,output:'analysis</think>42',reasoning:'analysis',final_answer:'42',reasoning_boundary_found:true})
 render(<QueryClientProvider client={client}><TraceViewer id="lab_trace" running tasks={['gsm8k']}/></QueryClientProvider>)
 await screen.findByText('working through the problem');expect(screen.getByText('0.120')).toBeInTheDocument()
 fireEvent.click(screen.getAllByText('generated').find(e=>e.closest('button'))!.closest('button')!)
 await screen.findByText('analysis</think>42');expect(screen.getByText('42')).toBeInTheDocument()
 expect(api.benchmarkTraceRecord).toHaveBeenCalledWith('lab_trace',0)
 fireEvent.click(screen.getByRole('button',{name:'Next'}))
 await waitFor(()=>expect(api.benchmarkTraces).toHaveBeenLastCalledWith('lab_trace',expect.objectContaining({cursor:200})))
 fireEvent.change(screen.getByLabelText('Grading outcome'),{target:{value:'fail'}})
 await waitFor(()=>expect(api.benchmarkTraces).toHaveBeenLastCalledWith('lab_trace',expect.objectContaining({cursor:0,outcome:'fail'})))
})

it('renders the actual ARC visible grid and omits local generation telemetry for agent traces',async()=>{
 vi.spyOn(api,'benchmarkTraces').mockResolvedValue({rows:[{offset:0,event:'agent_step',task:'arc_agi_3',benchmark:'arc_agi_3',timestamp:1,doc_id:'ls20'}],next_cursor:200,has_more:false,meta:{enabled:true,count:1,bytes:200,truncated:false,stats:{}},live:null})
 vi.spyOn(api,'benchmarkTraceRecord').mockResolvedValue({offset:0,doc_id:'ls20',event:'agent_step',task:'arc_agi_3',benchmark:'arc_agi_3',timestamp:1,output:'{"action":"ACTION1"}',sample:{visible_frame:{grid:[[0,1],[14,15]],state:'NOT_FINISHED'}}})
 render(<QueryClientProvider client={client}><TraceViewer id="arc_trace" mode="agent" running={false} tasks={['arc_agi_3']}/></QueryClientProvider>)
 fireEvent.click(await screen.findByRole('button',{name:/agent_step/}))
 await screen.findByRole('img',{name:'ARC visible frame'})
 expect(screen.getByText('Agent action')).toBeInTheDocument()
 expect(screen.queryByText('TTFT · seconds')).not.toBeInTheDocument()
})

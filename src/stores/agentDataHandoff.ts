import {create} from 'zustand'
export const useAgentDataHandoff=create<{vlmPath:string;setVlm:(path:string)=>void;clear:()=>void}>(set=>({vlmPath:'',setVlm:vlmPath=>set({vlmPath}),clear:()=>set({vlmPath:''})}))

"""Real forward hooks, causal patch/ablation controls and selected-activation gradients."""
import math
from .model_io import load,encode


def tensor_output(value):
    import torch
    if isinstance(value,torch.Tensor):return value,lambda t:t
    if isinstance(value,(tuple,list)) and value and isinstance(value[0],torch.Tensor):
        return value[0],lambda t:type(value)((t,*value[1:]))
    raise ValueError('Choose a module returning a tensor or a tuple/list whose first element is a tensor')


def analyze(c,output,progress,cancelled):
    import torch
    model,tok,device=load(c)
    modules={name:module for name,module in model.named_modules() if name}
    if not c.get('module'):
        return {'modules':[{'name':name,'type':type(module).__name__,'parameters':sum(p.numel() for p in module.parameters(recurse=False))} for name,module in modules.items()][:1000],
                'teaching_model':c['model_path']=='demo','note':'Select a module for an intervention. The built-in demo is randomly initialized and is not a trained language model.'}
    if c['module'] not in modules:raise ValueError('Selected module does not exist in this model')
    clean=encode(tok,c['clean_prompt'],c['context_tokens']);corrupt=encode(tok,c['corrupt_prompt'],c['context_tokens'])
    if len(clean)!=len(corrupt):raise ValueError('Clean and corrupted prompts must have the same token count for aligned patching')
    position=c['position'] if c['position']>=0 else len(clean)+c['position']
    if not 0<=position<len(clean):raise ValueError('Intervention token position is outside the prompt')
    module=modules[c['module']];cache={};activation=[];handles=[]
    call=c.get('call_index',0)
    def run(ids,mode):
        counter=[0]
        def hook(_,args,value):
            index=counter[0];counter[0]+=1
            if index!=call:return value
            tensor,rebuild=tensor_output(value)
            if tensor.ndim!=3 or tensor.shape[0]!=1 or tensor.shape[1]!=len(ids):raise ValueError('Select a module with [1, tokens, features] output')
            if mode=='clean':cache['value']=tensor.detach().clone()
            if mode=='corrupt':cache['corrupt']=tensor.detach().clone()
            if mode in ('patch','ablate'):
                modified=tensor.clone()
                modified[:,position]=cache['value'][:,position] if mode=='patch' else 0
                return rebuild(modified)
            if mode=='gradient':
                tensor.retain_grad();activation.append(tensor)
            return value
        embedding_handle=None
        if mode=='gradient':
            for parameter in model.parameters():parameter.requires_grad_(False)
            def differentiable_embedding(_,args,value):
                tensor,rebuild=tensor_output(value)
                return rebuild(tensor.detach().requires_grad_(True))
            embedding_handle=model.get_input_embeddings().register_forward_hook(differentiable_embedding)
        handle=module.register_forward_hook(hook)
        try:
            tensor=torch.tensor([ids],device=device)
            if mode=='gradient':
                logits=model(input_ids=tensor).logits
            else:
                with torch.inference_mode():logits=model(input_ids=tensor).logits
            if counter[0]<=call:raise ValueError('Module was called fewer times than call_index; check shared/looped block invocation')
            return logits[:,-1].float()
        finally:
            handle.remove()
            if embedding_handle:embedding_handle.remove()
    clean_logits=run(clean,'clean');corrupt_logits=run(corrupt,'corrupt')
    if cancelled():return {'stopped':True}
    target=c.get('target_token_id')
    if target is None:target=int(clean_logits.argmax(-1))
    if target<0 or target>=clean_logits.shape[-1]:raise ValueError('Target token ID is outside the vocabulary')
    patched=run(corrupt,'patch');ablated=run(corrupt,'ablate')
    outcomes={}
    for name,logits in [('clean',clean_logits),('corrupt',corrupt_logits),('patched',patched),('ablated',ablated)]:
        probs=logits.softmax(-1)[0];values,indices=probs.topk(min(5,len(probs)))
        outcomes[name]={'target_probability':float(probs[target]),'target_logit':float(logits[0,target]),'top_tokens':[{'id':int(i),'text':tok.decode([int(i)]),'probability':float(v)} for i,v in zip(indices,values)]}
    gradients=run(corrupt,'gradient');gradients[0,target].backward()
    grad=activation[0].grad if activation else None
    if grad is None:raise ValueError('Selected module does not influence the target logit through a differentiable path')
    delta=outcomes['clean']['target_probability']-outcomes['corrupt']['target_probability']
    restoration=(outcomes['patched']['target_probability']-outcomes['corrupt']['target_probability'])/delta if abs(delta)>1e-9 else None
    tokens=[]
    for index,identifier in enumerate(corrupt):
        tokens.append({'position':index,'token_id':identifier,'text':tok.decode([identifier]),
                       'activation_rms':float(cache['corrupt'][0,index].float().square().mean().sqrt()),
                       'gradient_rms':float(grad[0,index].float().square().mean().sqrt()),
                       'clean_corrupt_distance':float((cache['value'][0,index]-cache['corrupt'][0,index]).float().norm())})
    result={'module':c['module'],'call_index':call,'position':position,'target_token_id':target,'target_text':tok.decode([target]),'outcomes':outcomes,
            'tokens':tokens,'probability_restoration':restoration,'teaching_model':c['model_path']=='demo',
            'note':'One module invocation and token position were intervened on. Patch restores the clean activation; ablation sets it to zero. Gradients are of the selected next-token logit. Restoration can be negative or exceed one; it is not a universal feature-importance score. A random teaching model does not demonstrate learned semantic circuits.'}
    if any(not math.isfinite(t[k]) for t in tokens for k in ('activation_rms','gradient_rms','clean_corrupt_distance')):raise ValueError('Non-finite activations/gradients')
    return result

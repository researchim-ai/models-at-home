"""Instrumentation for actual local generation, preserving model-visible output."""
import inspect
import time
from .traces import LiveTokens


class Telemetry:
    def __init__(self,model,tokenizer,writer):
        self.model=model;self.tokenizer=tokenizer;self.writer=writer;self.context={};self.native_tokens=0;self.native_seconds=0.;self.request_seconds=0.;self.requests=0;self.generated_requests=0;self.estimated_tokens=0;self.ttfts=[];self.last_counts=[];self.last_ttft=None;self.last_input=None;self.last_input_tokens=None;self.last_output=None
        self.original=getattr(model,'generate',None)
        if self.original is not None:
            try:self.streamable='streamer' in inspect.signature(self.original).parameters
            except (ValueError,TypeError):self.streamable=False
            model.generate=self.generate
    def generate(self,*args,**kwargs):
        inputs=kwargs.get('input_ids',kwargs.get('inputs',args[0] if args else None));started=time.monotonic();streamer=None
        if self.writer.enabled and self.streamable and inputs is not None and inputs.shape[0]==1 and kwargs.get('num_beams',1)==1:
            streamer=LiveTokens(self.tokenizer,self.writer.output,self.context,started);kwargs['streamer']=streamer
        if inputs is not None and inputs.shape[0]==1 and self.writer.enabled:
            self.last_input=self.tokenizer.decode(inputs[0].tolist(),skip_special_tokens=False);self.last_input_tokens=inputs.shape[-1]
        result=self.original(*args,**kwargs);elapsed=time.monotonic()-started
        sequences=getattr(result,'sequences',result)
        if inputs is not None and hasattr(sequences,'shape'):
            suffix=sequences[:,inputs.shape[-1]:].tolist();eos=kwargs.get('eos_token_id',getattr(self.model.generation_config,'eos_token_id',None));eos=set(eos if isinstance(eos,list) else [eos])
            for row in suffix:
                length=next((i+1 for i,token in enumerate(row) if token in eos),len(row));self.native_tokens+=length;self.last_counts.append(length)
        if inputs is not None and inputs.shape[0]==1 and self.writer.enabled and hasattr(sequences,'shape'):
            self.last_output=self.tokenizer.decode(suffix[0],skip_special_tokens=False)
        self.native_seconds+=elapsed
        if streamer and streamer.first is not None:self.ttfts.append(streamer.first);self.last_ttft=streamer.first
        return result
    def summary(self):
        return {'model_requests':self.requests,'generation_requests':self.generated_requests,'generated_tokens':self.native_tokens,'generation_seconds':self.native_seconds,
                'generation_tokens_per_second':self.native_tokens/self.native_seconds if self.native_seconds else None,'request_seconds':self.request_seconds,
                'mean_request_seconds':self.request_seconds/self.requests if self.requests else None,'mean_ttft_seconds':sum(self.ttfts)/len(self.ttfts) if self.ttfts else None,
                'ttft_samples':len(self.ttfts),'decoded_output_tokens_estimate':self.estimated_tokens,
                'note':'Native generated-token counts include stop tokens; throughput measures model.generate time. Request latency includes harness work. Per-request timings are available only at batch size 1; TTFT requires supported streaming.'}
    def restore(self):
        if self.original is not None:self.model.generate=self.original

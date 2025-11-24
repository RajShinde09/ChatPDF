from langchain_core.callbacks.base import BaseCallbackHandler

class UsageLogger(BaseCallbackHandler):
    def on_llm_end(self, response, **kwargs):
        meta = None
        try:
            meta = response.generations[0][0].generation_info
        except:
            pass
        print("LLM USAGE:", meta)

from swift.plugin import ORM, orms
from math import sqrt
import statistics
import ast
import code
import swanlab
import re
import math
import os, json
from swift.plugin import ORM, orms

class trafficReward(ORM):
    def extract_mean_ptp(self, text: str) -> tuple[float, float]:
        num = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
        m_mean = re.search(rf"<\|mean=({num})\|>", text)
        m_ptp  = re.search(rf"<\|ptp=({num})\|>", text)
        if not (m_mean and m_ptp):
            raise ValueError("[reward err] no mean or ptp label")
        return float(m_mean.group(1)), float(m_ptp.group(1))
    
    def token_num_list(self, s):
        import re
        ms = list(re.finditer(r'<\|FP([+-]?\d+)/([+-]?\d+)\|>|<\|FP-NAN\|>', s))
        if not ms:
            return None
        out = []
        for m in ms:
            a, e = m.group(1), m.group(2)
            if a is None or e is None:
                out.append(None)
                continue
            a, e = int(a), int(e)
            mant = abs(a) / (10 ** (len(str(abs(a))) - 1))
            if a < 0:
                mant = -mant
            out.append(mant * (10 ** e))
        return out
    
    def str_to_list(self, s):
        try:
            x = ast.literal_eval(s)
            return x if isinstance(x, list) else None
        except:
            return None

    def nrmse(self, sample, label, global_mean):
        n_pairs = [(p, t) for p, t in zip(sample, label) if p is not None and t is not None]
        n = len(n_pairs)
        if n == 0:
            return None
        mse = sum((p - t) ** 2 for p, t in n_pairs) / n
        m  = global_mean
        if m == 0:
            return None
        return sqrt(mse) / abs(m)


    def __call__(self, completions, **kwargs):
        rewards = []
        solutions = kwargs.get('solution')

        state = kwargs.get('trainer_state')
        step = getattr(state, 'global_step', None)
        nrmse_list = []
        
        for solution, text_gen in zip(solutions, completions):
            num_real = self.token_num_list(solution)
            num_predit = self.token_num_list(text_gen)
            global_neam, global_ptp =self.extract_mean_ptp(solution)
            
            # If decoding fails, apply the minimum reward
            if(num_predit == None): 
                rewards.append(float(0))
                continue

            str_reward = 1
            format_reward = 0   # format reward
            acc_reward = 0      # accuracy reward

            # Length mismatch only yields partial format reward between 0 and 1
            if(len(num_predit) != len(num_real)):
                len_diff = abs(len(num_predit) - len(num_real))
                len_max = max(len(num_predit), len(num_real))
                format_reward = 1-(len_diff / len(num_real))
                if(len(num_predit) < len(num_real)):
                    print("[debug -> frward function] bad len diff ", len_diff, " reward ", format_reward)
            else:
                format_reward = 1.0

            # When decoding succeeds, use NRMSE-based reward with length discount if needed
            
            # Truncate to the overlap if lengths differ
            acc_discount_factor = 1
            if(len(num_predit) < len(num_real)):
                acc_discount_factor = len(num_predit)/len(num_real)
                num_real = num_real[0:len(num_predit)]
            elif(len(num_predit) > len(num_real)):
                num_predit = num_predit[0:len(num_real)]
            
            # Compute accuracy reward
            try:
                nrmse_err = self.nrmse(num_predit, num_real, global_neam)
                x_half = 0.3    # half reward range
                acc_reward = math.exp(- (math.log(2) / x_half) * nrmse_err)
            except Exception as e:
                print("[debug -> frward function] NRMSE conpute error")
                acc_reward = 0
                nrmse_err = 1
            
            # Aggregate final reward and remap to (-1, 1)
            reward = (acc_reward*2 + format_reward + str_reward) / 4
            reward = reward*2 - 1 # shift to (-1,1)

            nrmse_list.append(float(nrmse_err)) # record nrmse

            rewards.append(float(reward)) # record reward


        # # debug output
        if(len(nrmse_list)>0):
            print(f"[debug -> frward function] nrmse mean = {statistics.mean(nrmse_list):.2f}")
            print(f"[debug -> frward function], decode reward={str_reward} format reward={format_reward}, accreward = {acc_reward}")
            print("[debug -> frward function] all:", nrmse_list)

        return rewards


class nrmse_monitor(ORM):

    def extract_mean_ptp(self, text: str) -> tuple[float, float]:
        num = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
        m_mean = re.search(rf"<\|mean=({num})\|>", text)
        m_ptp  = re.search(rf"<\|ptp=({num})\|>", text)
        if not (m_mean and m_ptp):
            raise ValueError("[reward err] no mean or ptp label")
        return float(m_mean.group(1)), float(m_ptp.group(1))
    
    def token_num_list(self, s):
        import re
        ms = list(re.finditer(r'<\|FP([+-]?\d+)/([+-]?\d+)\|>|<\|FP-NAN\|>', s))
        if not ms:
            return None
        out = []
        for m in ms:
            a, e = m.group(1), m.group(2)
            if a is None or e is None:
                out.append(None)
                continue
            a, e = int(a), int(e)
            mant = abs(a) / (10 ** (len(str(abs(a))) - 1))
            if a < 0:
                mant = -mant
            out.append(mant * (10 ** e))
        return out
    
    def str_to_list(self, s):
        try:
            x = ast.literal_eval(s)
            return x if isinstance(x, list) else None
        except:
            return None

    def nrmse(self, sample, label, global_mean):
        n_pairs = [(p, t) for p, t in zip(sample, label) if p is not None and t is not None]
        n = len(n_pairs)
        if n == 0:
            return None
        mse = sum((p - t) ** 2 for p, t in n_pairs) / n
        m  = global_mean
        if m == 0:
            return None
        return sqrt(mse) / abs(m)


    def __call__(self, completions, **kwargs):
        rewards = []
        solutions = kwargs.get('solution')
        
        for solution, text_gen in zip(solutions, completions):
            num_predit = self.token_num_list(text_gen)
            num_real = self.token_num_list(solution)
            global_neam, global_ptp =self.extract_mean_ptp(solution)
            
            if(num_predit == None):
                print("err decode :", text_gen)
                continue
            if(len(num_predit) != len(num_real)):
                if(len(num_predit) < len(num_real)):
                    print("bad err len  ",len(num_predit),",",len(num_real))
                    continue
                # If prediction is longer than ground truth, truncate it before computing error
                num_predit = num_predit[0:len(num_real)]

            # Compute monitored NRMSE
            nrmse_err = self.nrmse(num_predit, num_real, global_neam)
            if(nrmse_err != None):
                reward = nrmse_err
            else:
                print("err nrmse")
                continue

            rewards.append(float(reward)) # record reward

        # Replace missing values with mean reward for stability
        rewards += [(sum(rewards)/len(rewards) if rewards else 0.0)] * max(0, len(completions) - len(rewards))

        return rewards

# Reward function that monitors MSE
class mse_monitor(ORM):
    def token_num_list(self,s):
        import re
        ms = list(re.finditer(r'<\|FP([+-]?\d+)/([+-]?\d+)\|>|<\|FP-NAN\|>',s))
        if not ms:return None
        r=[]
        for m in ms:
            a, e = m.group(1), m.group(2)
            if a is None or e is None:
                r.append(None)
                continue
            a,e=int(a),int(e)
            v=(abs(a)/10**(len(str(abs(a)))-1))*( -1 if a<0 else 1)*10**e
            r.append(v)
        return r
    def __call__(self,completions,**kw):
        rewards=[]
        for sol,txt in zip(kw.get('solution'),completions):
            p,t=self.token_num_list(txt),self.token_num_list(sol)
            if(p is None):continue
            if(len(p)>len(t)):  # truncate when prediction is longer
                p = p[0:len(t)]
            if p is None or t is None or len(p)!=len(t):continue
            pairs=[(x,y) for x,y in zip(p,t) if x is not None and y is not None]
            if not pairs: continue
            n=len(pairs);rewards.append(sum((x-y)**2 for x,y in pairs)/n)
        rewards+=[(sum(rewards)/len(rewards) if rewards else 0.0)]*max(0,len(completions)-len(rewards))
        return rewards

class mae_monitor(ORM):
    def token_num_list(self,s):
        import re
        ms = list(re.finditer(r'<\|FP([+-]?\d+)/([+-]?\d+)\|>|<\|FP-NAN\|>',s))
        if not ms:return None
        r=[]
        for m in ms:
            a, e = m.group(1), m.group(2)
            if a is None or e is None:
                r.append(None)
                continue
            a,e=int(a),int(e)
            v=(abs(a)/10**(len(str(abs(a)))-1))*( -1 if a<0 else 1)*10**e
            r.append(v)
        return r
    def __call__(self,completions,**kw):
        rewards=[]
        for sol,txt in zip(kw.get('solution'),completions):
            p,t=self.token_num_list(txt),self.token_num_list(sol)
            if(p is None):continue
            if(len(p)>len(t)):  # truncate when prediction is longer
                p = p[0:len(t)]
            if p is None or t is None or len(p)!=len(t):continue
            pairs=[(x,y) for x,y in zip(p,t) if x is not None and y is not None]
            if not pairs: continue
            n=len(pairs);rewards.append(sum(abs(x-y) for x,y in pairs)/n)
        rewards+=[(sum(rewards)/len(rewards) if rewards else 0.0)]*max(0,len(completions)-len(rewards))
        return rewards


class nmse_monitor(ORM):
    def extract_mean_ptp(self, text: str) -> tuple[float, float]:
        num = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
        m_mean = re.search(rf"<\|mean=({num})\|>", text)
        m_ptp  = re.search(rf"<\|ptp=({num})\|>", text)
        if not (m_mean and m_ptp):
            raise ValueError("[reward err] no mean or ptp label")
        return float(m_mean.group(1)), float(m_ptp.group(1))
    def token_num_list(self,s):
        import re
        r=[]
        for m in re.finditer(r'<\|FP([+-]?\d+)/([+-]?\d+)\|>|<\|FP-NAN\|>',s):
            a,e=m.group(1),m.group(2)
            if a is None or e is None:
                r.append(None)
                continue
            a,e=int(a),int(e)
            v=abs(a)/10**(len(str(abs(a)))-1)
            if a<0:v=-v
            r.append(v*10**e)
        return r or None
    def __call__(self,completions,**kw):
        rewards=[]
        for sol,txt in zip(kw.get('solution'),completions):
            p,t=self.token_num_list(txt),self.token_num_list(sol)
            if(p is None):continue
            if(len(p)>len(t)):  # truncate when prediction is longer
                p = p[0:len(t)]
            global_neam, global_ptp =self.extract_mean_ptp(sol)
            if p is None or t is None or len(p)!=len(t):continue
            rg=global_ptp  # use global peak-to-peak value
            if rg==0:continue
            pairs=[(x,y) for x,y in zip(p,t) if x is not None and y is not None]
            if not pairs: continue
            n=len(pairs)
            rewards.append(sum((x-y)**2 for x,y in pairs)/n/(rg**2))
        rewards+=[(sum(rewards)/len(rewards) if rewards else 0.0)]*max(0,len(completions)-len(rewards))
        return rewards

class nmae_monitor(ORM):
    def extract_mean_ptp(self, text: str) -> tuple[float, float]:
        num = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
        m_mean = re.search(rf"<\|mean=({num})\|>", text)
        m_ptp  = re.search(rf"<\|ptp=({num})\|>", text)
        if not (m_mean and m_ptp):
            raise ValueError("[reward err] no mean or ptp label")
        return float(m_mean.group(1)), float(m_ptp.group(1))
    def token_num_list(self,s):
        import re
        r=[]
        for m in re.finditer(r'<\|FP([+-]?\d+)/([+-]?\d+)\|>|<\|FP-NAN\|>',s):
            a,e=m.group(1),m.group(2)
            if a is None or e is None:
                r.append(None)
                continue
            a,e=int(a),int(e)
            v=abs(a)/10**(len(str(abs(a)))-1)
            if a<0:v=-v
            r.append(v*10**e)
        return r or None
    def __call__(self,completions,**kw):
        rewards=[]
        for sol,txt in zip(kw.get('solution'),completions):
            p,t=self.token_num_list(txt),self.token_num_list(sol)
            if(p is None):continue
            if(len(p)>len(t)):  # truncate when prediction is longer
                p = p[0:len(t)]
            global_neam, global_ptp =self.extract_mean_ptp(sol)
            if p is None or t is None or len(p)!=len(t):continue
            rg=global_ptp # use global peak-to-peak value
            if rg==0:continue
            pairs=[(x,y) for x,y in zip(p,t) if x is not None and y is not None]
            if not pairs: continue
            n=len(pairs)
            rewards.append(sum(abs(x-y) for x,y in pairs)/n/rg)
        rewards+=[(sum(rewards)/len(rewards) if rewards else 0.0)]*max(0,len(completions)-len(rewards))
        return rewards

class nrmae_monitor(ORM):
    def extract_mean_ptp(self, text: str) -> tuple[float, float]:
        num = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
        m_mean = re.search(rf"<\|mean=({num})\|>", text)
        m_ptp  = re.search(rf"<\|ptp=({num})\|>", text)
        if not (m_mean and m_ptp):
            raise ValueError("[reward err] no mean or ptp label")
        return float(m_mean.group(1)), float(m_ptp.group(1))
    def token_num_list(self,s):
        import re
        m=list(re.finditer(r'<\|FP([+-]?\d+)/([+-]?\d+)\|>|<\|FP-NAN\|>',s))
        if not m:return None
        r=[]
        for mm in m:
            a,e=mm.group(1),mm.group(2)
            if a is None or e is None:
                r.append(None)
                continue
            a,e=int(a),int(e)
            v=abs(a)/10**(len(str(abs(a)))-1)
            if a<0:v=-v
            r.append(v*10**e)
        return r
    def __call__(self,completions,**kw):
        rewards=[]
        for sol,txt in zip(kw.get('solution'),completions):
            p,t=self.token_num_list(txt),self.token_num_list(sol)
            if(p is None):continue
            if(len(p)>len(t)):  # truncate when prediction is longer
                p = p[0:len(t)]
            global_neam, global_ptp =self.extract_mean_ptp(sol)
            if p is None or t is None or len(p)!=len(t):continue
            n_pairs=[(x,y) for x,y in zip(p,t) if x is not None and y is not None]; 
            if not n_pairs: continue
            n=len(n_pairs);m=global_neam  # use global mean
            if m==0:continue
            mae=sum(abs(x-y) for x,y in n_pairs)/n
            rewards.append(mae/abs(m))
        rewards+=[(sum(rewards)/len(rewards) if rewards else 0.0)]*max(0,len(completions)-len(rewards))
        return rewards

class ctx_saver(ORM):
    def __init__(self, path=None):
        self.path = path or os.getenv("GRPO_JSONL", "grpo_context.jsonl")
    def __call__(self, completions, **kw):
        ctxs = kw.get("messages", "")                            # grab messages per spec
        sols = kw.get("solution", kw.get("target", ""))          # ground-truth sequences
        comps = completions if isinstance(completions, (list, tuple)) else [completions]
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            for c, x, s in zip(ctxs, comps, sols):
                f.write(json.dumps({"context": c, "completions": x, "solutions": s}, ensure_ascii=False) + "\n")
        return [0.0] * len(comps)


# Register into orms (names used by --reward_funcs)
orms['trafficReward'] = trafficReward
orms['nrmse_monitor'] = nrmse_monitor
orms['nrmae_monitor'] = nrmae_monitor
orms['mse_monitor'] = mse_monitor
orms['mae_monitor'] = mae_monitor
orms['nmse_monitor'] = nmse_monitor
orms['nmae_monitor'] = nmae_monitor
orms["ctx_saver"] = ctx_saver

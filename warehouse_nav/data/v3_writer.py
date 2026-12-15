import numpy as np

class BufferedWriter:
    def __init__(self,group,batch=16):
        self.group=group;self.batch=batch;self.rows=[]
    def append(self,row):
        # Camera tensors may share mutable memory. Own each observation.
        self.rows.append({k:np.asarray(v).copy() for k,v in row.items()})
        if len(self.rows)>=self.batch:self.flush()
    def flush(self):
        if not self.rows:return
        for name in self.rows[0]:
            values=np.stack([r[name] for r in self.rows])
            if name=="event_type":values=values.astype("S24")
            g=self.group
            if name not in g:
                g.create_dataset(name,shape=(0,*values.shape[1:]),maxshape=(None,*values.shape[1:]),
                                 dtype=values.dtype,chunks=(min(self.batch,4),*values.shape[1:]),compression="lzf")
            ds=g[name];old=len(ds);ds.resize(old+len(values),axis=0);ds[old:]=values
        self.rows.clear()

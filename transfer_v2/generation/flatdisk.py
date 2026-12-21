"""Aligned POSIX I/O for entire unmodified BF16 rows. The representation and index never change."""
import os,mmap,errno,threading
from contextlib import contextmanager
import numpy as np
SECTOR=4096
def aligned(shape,dtype=np.int16):
 n=int(np.prod(shape,dtype=np.int64));size=np.dtype(dtype).itemsize
 b=np.empty(n*size+SECTOR,np.uint8)
 i=(-b.ctypes.data)%SECTOR
 a=b[i:i+n*size].view(dtype).reshape(shape)
 assert a.ctypes.data%SECTOR==0
 return a
def open_at(file,access,direct):
 flag=getattr(os,'O_DIRECT',0)if direct else 0
 fd=os.open(file,access|flag)
 if hasattr(os,'posix_fadvise'):os.posix_fadvise(fd,0,0,os.POSIX_FADV_RANDOM)
 return fd
def fill(fd,offset,buffer):
 view=memoryview(buffer).cast('B')
 while len(view):
  got=os.preadv(fd,[view],int(offset))
  if got<=0:raise EOFError((offset,len(view)))
  view=view[got:];offset+=got
def write(fd,offset,buffer):
 view=memoryview(buffer).cast('B')
 while len(view):
  sent=os.pwritev(fd,[view],int(offset))
  if sent<=0:raise IOError((offset,len(view)))
  view=view[sent:];offset+=sent
class Writer:
 """Commit contiguous spans in a batch. The caller can resume at any gap in its manifest."""
 def __init__(self,arr,direct=True):
  self.arr=arr;self.stride=int(arr.strides[0])
  self.fd=open_at(arr.filename,os.O_WRONLY,direct)
 def __call__(self,indices,vs):
  assert vs.shape[0]==len(indices) and vs.shape[1:]==self.arr.shape[1:] and vs.dtype==self.arr.dtype
  if len(indices)==0:return
  assert vs.flags.c_contiguous and vs.ctypes.data%SECTOR==0 and int(vs.strides[0])==self.stride
  ids=np.asarray(indices)
  assert ids.min()>=0 and ids.max()<len(self.arr)
  cuts=list(np.flatnonzero(np.diff(ids)!=1)+1)+[len(ids)]
  start=0
  for end in cuts:
   write(self.fd,int(ids[start])*self.stride,vs[start:end]);start=end
 def close(self):
  os.fdatasync(self.fd);os.close(self.fd)
def pinned(shape,dtype=None):
 import torch
 dtype=dtype or torch.bfloat16
 n=int(np.prod(shape,dtype=np.int64))
 source=torch.empty(n+SECTOR,dtype=dtype,pin_memory=True)
 bytes=source.element_size()
 offset=((-source.data_ptr())%SECTOR)//bytes
 arr=source.narrow(0,offset,n).view(shape)
 assert arr.is_pinned() and arr.data_ptr()%SECTOR==0
 return arr

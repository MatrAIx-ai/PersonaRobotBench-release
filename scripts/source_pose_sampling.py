"""Analysis/runtime resampling only; never authors or modifies source samples."""
import numpy as np

def between_positions(p0,p1,fraction):
    if not 0<=fraction<=1+1e-9:raise ValueError('Interpolation must stay inside an original interval')
    u=min(1.,fraction)
    return (1-u)*p0+u*p1

def between_quaternions(q0,q1,fraction):
    if not 0<=fraction<=1+1e-9:raise ValueError('Interpolation must stay inside an original interval')
    if fraction<=0:return np.asarray(q0).copy()
    if fraction>=1:return np.asarray(q1).copy()
    q0=np.asarray(q0,float);q1=np.asarray(q1,float)
    dot=np.sum(q0*q1,axis=-1,keepdims=True);q1=np.where(dot<0,-q1,q1);dot=np.clip(abs(dot),0,1)
    theta=np.arccos(dot);sine=np.sin(theta);u=fraction
    result=np.where(dot>.9995,(1-u)*q0+u*q1,
                    np.sin((1-u)*theta)/np.maximum(sine,1e-12)*q0+np.sin(u*theta)/np.maximum(sine,1e-12)*q1)
    return result/np.linalg.norm(result,axis=-1,keepdims=True)

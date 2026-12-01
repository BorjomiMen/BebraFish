"""Measure the equivalent ellipse of an annotated soma contour."""
import numpy as np


def measure(points):
    p = np.asarray(points, dtype=float)
    origin = p.mean(axis=0); p = p-origin
    x,y=p.T; u,v=np.roll(p,-1,axis=0).T
    c=x*v-u*y; signed=c.sum()/2
    cx=((x+u)*c).sum()/(6*signed); cy=((y+v)*c).sum()/(6*signed)
    xx=((x*x+x*u+u*u)*c).sum()/(12*signed)-cx*cx
    yy=((y*y+y*v+v*v)*c).sum()/(12*signed)-cy*cy
    xy=((2*x*y+x*v+u*y+2*u*v)*c).sum()/(24*signed)-cx*cy
    cov=np.array([[xx,xy],[xy,yy]])
    values,vectors=np.linalg.eigh(cov); major,minor=4*np.sqrt(values[::-1])
    angle=np.arctan2(vectors[1,1],vectors[0,1]); angle=(angle+np.pi/2)%np.pi-np.pi/2
    area=abs(signed); per=np.linalg.norm(p-np.roll(p,-1,axis=0),axis=1).sum()
    return dict(area_px2=float(area),equivalent_diameter_px=float(2*np.sqrt(area/np.pi)),
        major_axis_px=float(major),minor_axis_px=float(minor),aspect_ratio=float(major/minor),
        perimeter_px=float(per),circularity=float(4*np.pi*area/per**2),
        orientation_deg=float(np.degrees(angle)),centroid_x=float(cx+origin[0]),centroid_y=float(cy+origin[1]))

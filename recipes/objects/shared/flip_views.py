from batch import *

import bpy
bpy.ops.wm.open_mainfile(filepath=str(A/'Wahaha_flip.blend'))
sc=bpy.context.scene;sc.render.resolution_percentage=100;sc.render.resolution_x=608;sc.render.resolution_y=608
sc.cycles.samples=5;sc.cycles.max_bounces=10;sc.render.use_persistent_data=True
sc.camera.data.ortho_scale=.278
for i in range(151):
 sc.frame_set(i+1);sc.render.filepath=str(R/('seq%03d.png'%i));bpy.ops.render.render(write_still=True)

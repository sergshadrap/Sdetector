# sdetector: on-camera person detection for GK7205V300 + Majestic

What it is: a small program that finds people (or other COCO classes) on the camera's own SoC, with no cloud and no extra hardware. It takes frames from Majestic's VPSS channels in memory, finds moving regions with the IVE hardware, cuts a window around the target and checks it with YOLO26n (ncnn, fp16) - about 0.8 s per check. On an intrusion it prints one EVENT line and saves a JPEG with the boxes. By default maximal matrix arithmetic (with winograd is on) is on. NEON instructions are in use. 
The detector is a part of complex automation "MPP style" structure , that can interact with other automation modules and servers , exchange the messages and send intrusion photos over SMTP to users.
That explain a bit complexity in run environment for the detector. 

Tested on: GK7205V300, IMX335, 128 MB, kernel 4.9.37. RSS ~33 MB (peak ~41 MB), model 4.8 MB.

How to use: 
- Prepare video source in majestic : setup ch0 - native 2592x1944x20fps and  ch1- 640x480x15fps , arrange secured perimeter in majestic "motion detection" , you don't need switching on native motion detector - only zone is important (read from /etc/majestic.yaml). Majestic must be running.
- Copy bin/sdetector, lib/ (the vendor ive_neo and mpi_neo libraries and libstubs.so) and model/ bin and param files , stop other copies, then
  cd /detector and  run  LD_LIBRARY_PATH=./lib/ive_neo:./lib/mpi_neo LD_PRELOAD=./lib/libstubs.so ./bin/sdetector --model=./model/yolo26n-fp16_256_192 --scene=indoor
- Or you can just simple copy detector-install.sh into /tmp and run, it setup the files, then run as was showed before: 
LD_LIBRARY_PATH=./lib/ive_neo:./lib/mpi_neo LD_PRELOAD=./lib/libstubs.so ./bin/sdetector --model=./model/yolo26n-fp16_256_192 --scene=indoor (the parameters you choose are up to you).
Second variant of the run you might like (at the background) :
cd /detector; nohup LD_LIBRARY_PATH=./lib/ive_neo:./lib/mpi_neo LD_PRELOAD=./lib/libstubs.so ./bin/sdetector --model=./model/yolo26n-fp16_256_192 --scene=indoor > /tmp/detect.log 2>&1 &
  
Memory on 128 MB boards is tight (see OpenIPC/firmware#2828): set isp.blkCnt to 5 (it gives back ~7 MB; the cost is a dropped frame per JPEG snapshot). The detector also skips a job while MemAvailable is below 15 MB (--min-avail).
Two video channels are in use , ch0 - native 2592x1944x20fps  -VPSS get frames there, ch1- 640x480x15fps -IVE check the movement there. 

Night: YOLO gets a grey picture while Majestic's night mode is on; the e-mail picture stays in colour. --scene indoor|outdoor and --range near|far are presets . If the sensor delivers far fewer frames than video1.fps (slow shutter at dusk), it writes a warning to the log.

Limits:  YOLO26 is Ultralytics AGPL-3.0.

# sdetector: on-camera person detection for GK7205V300 + Majestic

What it is: a small program that finds people (or other COCO classes) on the camera's own SoC, with no cloud and no extra hardware. It takes frames from Majestic's VPSS channels in memory, finds moving regions with the IVE hardware, cuts a window around the target and checks it with YOLO26n (ncnn, fp16) - about 0.8 s per check. On an intrusion it prints one EVENT line and saves a JPEG with the boxes. By default maximal matrix arithmetic (with winograd is on) is on. NEON instructions are in use. 
The detector is a part of complex automation "MPP style" structure , that can interact with other automation modules and servers , exchange the messages and send intrusion photos over SMTP to users.
That explain a bit complexity in run environment for the detector. 

Tested on: GK7205V300, IMX335, 128 MB, kernel 4.9.37. RSS ~33 MB (peak ~41 MB), model 4.8 MB.

How to use: 
- Prepare video source in majestic : setup ch0 - native 2592x1944x20fps and  ch1- 640x480x15fps , arrange secured perimeter in majestic "motion detection" , you don't need switching on native motion detector - only zone is important (read from /etc/majestic.yaml). Majestic must be running.
- Copy bin/sdetector, lib/ (the vendor ive_neo and mpi_neo libraries and libstubs.so) and model/ bin and param files , stop other copies, then
  cd /detector and  run  LD_LIBRARY_PATH=./lib/ive_neo:./lib/mpi_neo LD_PRELOAD=./lib/libstubs.so ./bin/sdetector --model=./model/yolo26n-fp16_256_192 --scene=indoor
- Or you can just simple copy detector-install.sh into /tmp and run, it setup the files, then run as was showed before  : 
LD_LIBRARY_PATH=./lib/ive_neo:./lib/mpi_neo LD_PRELOAD=./lib/libstubs.so ./bin/sdetector --model=./model/yolo26n-fp16_256_192 --scene=indoor (the parameters you choose are up to you).
# DON'T FORGET delete  detector-install.sh or reboot the camera before the run, you might out of memory!
# Sometime on new firmware you will need change allocator set_allocator cma 48M and reboot. It changes memory allocator from auto.
Second variant of the run you might like (at the background) :
- cd /detector; nohup LD_LIBRARY_PATH=./lib/ive_neo:./lib/mpi_neo LD_PRELOAD=./lib/libstubs.so ./bin/sdetector --model=./model/yolo26n-fp16_256_192 --scene=indoor > /tmp/detect.log 2>&1 &
  
Memory on 128 MB boards is tight (see OpenIPC/firmware#2828): set isp.blkCnt to 5 (it gives back ~7 MB; the cost is a dropped frame per JPEG snapshot). The detector also skips a job while MemAvailable is below 15 MB (--min-avail). Two video channels are in use , ch0 - native 2592x1944x20fps  -VPSS get frames there, ch1- 640x480x15fps -IVE check the movement there. 

Night: YOLO gets a grey picture while Majestic's night mode is on; the e-mail picture stays in colour. --scene indoor|outdoor and --range near|far are presets . If the sensor delivers far fewer frames than video1.fps (slow shutter at dusk), it writes a warning to the log.

A bit more about the options - default in ()  I left technical debug parameters with no comments : 

- --model (./model/yolo26n-fp16_256_192) yolo26 files for usage,
- --fp32(--fp16) - I don't recommend it for changing,
- --out (/tmp/sdetector) the directory for output pictures and logs, 
- --keep 10,
- --classes (0) - standard COCO classes 0 -humans,
- --conf 0.45 (0.30-0.99) - the confidence level that means the event,
- --vote 2/3, 
- --scene indoor|outdoor, 
- --range near|mid|far - how big in proportion to the screen the object is going to be,
- --gray off|on|night (off) - gray mode for images,
- --motion-gap 1 (1-8),
- --fps-drop 30 (0 = off),
- --min-avail 15000 - memory keeper - that limits minimal memory gap when the system will miss to run,
- --night-confirm on|off (on) - by default the detector will double check night intrusions,
- --save-gap 5,
- --sad-thr 100,
- --min-cluster 4,
- --gap 96,
- --margin 15,
- --roi-mode feet|inside|touch - how does the system will interpret intrusion -if the intruder only tough the border, or it fit inside or full inside the area ,
- --no-roi,
- --min-h 128,
- --ev-h 512,
- --ev-max 1024,
- --debug-crops=N,
- --status 30,
- --frames,
- --verbose. 

The current presets: 
    - indoor = grey at night, conf 0.50, min window 450 px; 
    - outdoor = grey at night, conf 0.45, min window 128 px (untested guess); 
    range near/mid/far = 450/256/128 px. 
    Explicit options override presets, wherever they stand. 
    
    Job line: #N win=(x,y) WxH [(enlarged)|(reduced)] yolo=..ms queue=..ms: *person 0.89 (x1,y1)-(x2,y2) Y=.. sat=..%;  -> positive|INTRUSION; Y/sat = mean brightness and share of saturated pixels inside the box.

Limits:  YOLO26 is Ultralytics AGPL-3.0.

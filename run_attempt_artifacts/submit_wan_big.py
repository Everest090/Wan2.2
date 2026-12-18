import json, urllib.request, time, uuid
prompt = {
  "1": {"class_type":"UnetLoaderGGUF","inputs":{"unet_name":"Wan2.2-TI2V-5B-Q4_K_M.gguf"}},
  "2": {"class_type":"CLIPLoader","inputs":{"clip_name":"umt5_xxl_fp8_e4m3fn_scaled.safetensors","type":"wan","device":"cpu"}},
  "3": {"class_type":"VAELoader","inputs":{"vae_name":"wan2.2_vae.safetensors"}},
  "4": {"class_type":"CLIPTextEncode","inputs":{"text":"A red ball bouncing on a table","clip":["2",0]}},
  "5": {"class_type":"CLIPTextEncode","inputs":{"text":"","clip":["2",0]}},
  "6": {"class_type":"Wan22ImageToVideoLatent","inputs":{"vae":["3",0],"width":320,"height":192,"length":9,"batch_size":1}},
  "7": {"class_type":"ModelSamplingSD3","inputs":{"model":["1",0],"shift":5.0}},
  "8": {"class_type":"KSampler","inputs":{"model":["7",0],"seed":42,"steps":4,"cfg":1.0,"sampler_name":"euler","scheduler":"simple","positive":["4",0],"negative":["5",0],"latent_image":["6",0],"denoise":1.0}},
  "9": {"class_type":"VAEDecode","inputs":{"samples":["8",0],"vae":["3",0]}},
  "10":{"class_type":"SaveImage","inputs":{"images":["9",0],"filename_prefix":"wan_attempt/medium"}}
}
body = json.dumps({"prompt": prompt, "client_id": str(uuid.uuid4())}).encode()
req = urllib.request.Request("http://127.0.0.1:8188/prompt", data=body, headers={"Content-Type":"application/json"})
try:
    r = urllib.request.urlopen(req, timeout=60)
    out = json.loads(r.read())
    print("SUBMITTED:", out, flush=True)
except urllib.error.HTTPError as e:
    print("SUBMIT REJECTED:", e.code, e.read().decode()[:2000]); raise SystemExit(1)
pid = out["prompt_id"]
t0=time.time()
while time.time()-t0 < 1500:
    time.sleep(5)
    try:
        h = json.loads(urllib.request.urlopen(f"http://127.0.0.1:8188/history/{pid}", timeout=30).read())
    except Exception as e:
        print("poll err", e, flush=True); continue
    if pid in h:
        rec=h[pid]
        print("STATUS:", rec.get("status"), flush=True)
        print("OUTPUTS:", json.dumps(rec.get("outputs"), indent=1)[:1500], flush=True)
        for m in rec.get("status",{}).get("messages",[]):
            ev=m[0]; info=m[1]
            if ev in ("execution_error","execution_interrupted"):
                print("ERROR EVENT:", ev, json.dumps(info)[:2500], flush=True)
        break
    print(f"waiting {int(time.time()-t0)}s ...", flush=True)
else:
    print("TIMEOUT waiting for prompt", flush=True)

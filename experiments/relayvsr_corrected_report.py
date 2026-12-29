"""Build evidence report for the corrected, manually accepted source batch only."""
import argparse, base64, csv, hashlib, html, io, json, re, shutil
import statistics, subprocess, tempfile, zipfile
from pathlib import Path
from fractions import Fraction
from PIL import Image, ImageDraw

SOURCE_SHA = "c746133181f3afbb2b2a27d19a1b44fba6b6765f3db716b74680710237263f5a"
LANES = ("source", "tela", "lightx2v")
NAMES = ["冰岛","日本","瑞士","新西兰","挪威","智利","纳米比亚","加拿大","印度尼西亚","美国"]
LABELS = {"source": "原片 · 1344×768", "tela": "Tela · UHD 4K", "lightx2v": "LightX2V · UHD 4K"}
FRAMES = (0,62,123)
def sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f, "sha256").hexdigest()
def call(argv,timeout=240):
    return subprocess.run(argv, check=True, capture_output=True, timeout=timeout)
def manifest(root,expected):
    p=root/"manifest.json"
    assert sha(p)==expected,(p,"manifest SHA mismatch")
    data=json.loads(p.read_text(encoding="utf-8-sig"))
    assert data["status"]=="passed",p
    recs={r["filename"]:r for r in data["files"]}
    assert len(data["files"])==len(recs)==10,p
    return data,recs
def probe(p,shape):
    s=json.loads(call(["ffprobe","-v","error","-show_streams","-of","json",str(p)]).stdout)["streams"]
    v=[x for x in s if x["codec_type"]=="video"]
    assert len(v)==1 and not any(x["codec_type"]=="audio" for x in s),p
    v=v[0]
    assert (v["width"],v["height"],Fraction(v["avg_frame_rate"]),int(v["nb_frames"]),v["codec_name"])==(*shape,24,124,"h264"),p
def ssim(src,sr):
    # same 16:9 center crop, same frame indices, no high resolution ground truth
    r=call(["ffmpeg","-hide_banner","-nostats","-threads","2","-i",str(src),"-threads","2","-i",str(sr),
        "-filter_complex_threads","2","-filter_complex",
        "[0:v]crop=1344:756:0:6,format=yuv420p,setpts=PTS-STARTPTS[a];[1:v]scale=1344:756:flags=lanczos,format=yuv420p,setpts=PTS-STARTPTS[b];[a][b]ssim=shortest=1",
        "-an","-f","null","-"])
    s=r.stderr.decode("utf-8","replace")
    matches=re.findall(r"All:([0-9.]+)",s)
    frames=re.findall(r"frame=\s*(\d+)",s)
    assert len(matches)==1 and frames and int(frames[-1])==124,(src,sr,s)
    return float(matches[0])
def get_imgs(p,source):
    with tempfile.TemporaryDirectory(prefix="relayvsr-frames-") as d:
        out=Path(d)/"frame%02d.png"
        select="select="+r"+".join(r"eq(n\,%d)"%n for n in FRAMES)
        call(["ffmpeg","-hide_banner","-loglevel","error","-threads","2","-i",str(p),
              "-vf", select, "-fps_mode","vfr","-frames:v","3","-threads","1",str(out)])
        files=sorted(Path(d).glob("frame*.png"))
        assert len(files)==3,p
        result=[]
        for f in files:
            with Image.open(f) as im: result.append(im.convert("RGB"))
    if source: result=[im.crop((0,6,1344,762)) for im in result]
    return result
def jpeg_url(im):
    fd=io.BytesIO()
    im.save(fd,format="JPEG",quality=89,optimize=True,subsampling=0)
    return "data:image/jpeg;base64,"+base64.b64encode(fd.getvalue()).decode("ascii")
def thumbs(p,source):
    frames=get_imgs(p,source)
    urls=[jpeg_url(im.resize((640,360),Image.Resampling.LANCZOS)) for im in frames]
    im=frames[1]; w,h=im.size
    detail=im.crop((round(w*.375),round(h*.375),round(w*.625),round(h*.625)))
    urls.append(jpeg_url(detail.resize((640,360),Image.Resampling.NEAREST if source else Image.Resampling.LANCZOS)))
    return urls
def num(v):
    return f"{v:.3f}" if isinstance(v,(int,float)) else "未记录"
def item_num(r,key):
    v=r[key]; assert isinstance(v,(int,float)) and v>=0,(r["filename"],key,v)
    return v
def digest_paths(roots,expected):
    M,R={},{}
    for lane in LANES:
        M[lane],R[lane]=manifest(roots[lane],expected[lane])
    names=sorted(R["source"])
    assert set(names)==set(R["tela"])==set(R["lightx2v"])
    for n in names:
        assert Path(n).name==n
        s=R["source"][n]
        assert "/source-pika-t2va-encoder50-corrected/" in s["path"],n
        assert R["tela"][n]["input_sha256"]==R["lightx2v"][n]["source_sha256"]==s["sha256"],n
        for lane in LANES:
            p=roots[lane]/n; r=R[lane][n]
            assert p.stat().st_size==r["bytes"] and sha(p)==r["sha256"],p
            probe(p,(1344,768) if lane=="source" else (3840,2160))
    return M,R,names
def main():
    ap=argparse.ArgumentParser()
    for lane in LANES: ap.add_argument("--"+lane,type=Path,required=True)
    ap.add_argument("--tela-manifest-sha",required=True)
    ap.add_argument("--lightx2v-manifest-sha",required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    roots={g:getattr(args,g) for g in LANES}
    expected={"source":SOURCE_SHA,"tela":args.tela_manifest_sha,"lightx2v":args.lightx2v_manifest_sha}
    M,R,names=digest_paths(roots,expected)
    out=args.output; out.mkdir(parents=True,exist_ok=False)
    print("VERIFIED 30/30 source-linked videos",flush=True)
    rows, cards=[],[]
    for n in names:
        s,t,l=[R[g][n] for g in LANES]
        country=NAMES[s["index"]-1]; i=s["index"]
        r={"index":i,"country":country,"country_en":s["country"],"filename":n,"seed":s["seed"],
           "source_request_s":item_num(s,"request_wall_seconds"),
           "source_reused":bool(s.get("reused_visual_sample",False)),
           "tela_native_s":item_num(t,"render_seconds"),"tela_post_s":item_num(t,"postprocess_seconds"),
           "tela_peak_mib":item_num(t,"peak_gpu_memory_mib"),
           "light_native_and_io_s":item_num(l,"render_seconds"),"light_final_s":item_num(l,"final_encode_seconds"),
           "light_peak_mib":item_num(l,"peak_gpu_memory_mib"),
           "tela_source_ssim":ssim(roots["source"]/n,roots["tela"]/n),
           "light_source_ssim":ssim(roots["source"]/n,roots["lightx2v"]/n),
           **{f"{g}_bytes":R[g][n]["bytes"] for g in LANES},
           **{f"{g}_sha256":R[g][n]["sha256"] for g in LANES}}
        rows.append(r)
        cols=[]
        for g in LANES:
            urls=thumbs(roots[g]/n, g=="source")
            timing= {"source":f'请求 {num(r["source_request_s"])} 秒'+("（复用原样片）" if r["source_reused"] else ""),
                     "tela":f'原生 {num(r["tela_native_s"])} 秒 · 后处理 {num(r["tela_post_s"])} 秒 · 峰值 {r["tela_peak_mib"]:,} MiB',
                     "lightx2v":f'原生+I/O {num(r["light_native_and_io_s"])} 秒 · 后处理 {num(r["light_final_s"])} 秒 · 峰值 {r["light_peak_mib"]:,} MiB'}[g]
            labels=("首帧 · 0.00 s","中间帧 · 2.58 s","末帧 · 5.125 s","中间帧 · 中央局部放大")
            pics="".join(f'<figure><img loading="lazy" src="{u}" alt="{html.escape(country)} {LABELS[g]} {lab}"><figcaption>{lab}</figcaption></figure>' for u,lab in zip(urls,labels))
            cols.append(f'<div><h3>{LABELS[g]}</h3><p class="metric">{timing}</p>{pics}</div>')
        warning='<p class="warning">本片左上出现 BBC 样式生成文字标识，严格无文字验收未通过。两路使用同一个未修改源片；不表示视频来自 BBC，不可作为无水印成片。</p>' if i==7 else ""
        cards.append(f'<article><h2>{i:02d}. {country} <small>{html.escape(s["country"])}</small></h2>{warning}<p>源重投影 SSIM · Tela {r["tela_source_ssim"]:.6f} / LightX2V {r["light_source_ssim"]:.6f}</p><div class="grid">{"".join(cols)}</div></article>')
        print("REPORT_ITEM",n,r["tela_source_ssim"],r["light_source_ssim"],flush=True)
    fields=list(rows[0])
    with (out/"per_video.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    numeric=[k for k,v in rows[0].items() if isinstance(v,(int,float)) and not isinstance(v,bool) and k not in ("index","seed")]
    medians={k:statistics.median([r[k] for r in rows]) for k in numeric}
    warm_medians={k:statistics.median([r[k] for r in rows[1:]]) for k in numeric if k.endswith("_s")}
    totals={k:sum(r[k] for r in rows) for k in numeric if k.endswith("_s") and not k.startswith("source")}
    tpeak=M["tela"]["native_batch_metrics"]["peak_gpu_memory_mib"]
    lpeak=M["lightx2v"]["peak_gpu_memory_mib"]
    summary={"database":"corrected 50-layer source only","manifest_sha256":expected,"files_verified":30,
             "semantic_nature_scene":10,"strict_no_text":9,"namibia_quality_note":"BBC-like generated text; technical comparison only, not actual BBC source",
             "resolution":{"source":"1344x768","native":"5376x3072","delivery":"3840x2160"},"frames":124,"fps":24,
             "median":medians,"warm_median_excluding_first":warm_medians,"totals":totals,
             "peak_gpu_mib":{"tela":tpeak,"lightx2v":lpeak},
             "tela_native_batch_metrics":M["tela"]["native_batch_metrics"],
             "lightx2v_startup_seconds":M["lightx2v"]["startup_seconds"],"lightx2v_function_seconds":M["lightx2v"]["total_seconds"],
             "method":"All 124 frames SSIM YUV420P between source cropped 1344x756 and Lanczos-reduced output to same 1344x756. Measures source recovery, no 4K ground truth. Timings from different stages; native and native+I/O not identical scope."}
    (out/"metrics_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    for g in LANES: shutil.copyfile(roots[g]/"manifest.json",out/f"{g}.manifest.json")
    table="".join(f'<tr><th>{r["country"]}</th><td>{num(r["tela_native_s"])}</td><td>{num(r["tela_post_s"])}</td><td>{num(r["light_native_and_io_s"])}</td><td>{num(r["light_final_s"])}</td><td>{r["tela_peak_mib"]:,}</td><td>{r["light_peak_mib"]:,}</td><td>{r["tela_source_ssim"]:.6f}</td><td>{r["light_source_ssim"]:.6f}</td></tr>' for r in rows)
    style="""*{box-sizing:border-box}body{font-family:system-ui,'Microsoft YaHei',sans-serif;margin:0;background:#eef1f5;color:#182b41}main{max-width:1480px;margin:auto;padding:30px}section,article{background:white;border:1px solid #dce3ea;border-radius:14px;margin:18px 0;padding:20px}h1{font-size:clamp(24px,4vw,38px);margin:0}h2{margin:0 0 10px}h3{font-size:17px;margin:8px 0}small{font-weight:400;color:#687684}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}.grid>div{min-width:0}.metric{min-height:43px;font-size:13px;color:#405972}p{line-height:1.55}figure{margin:0 0 13px}img{display:block;width:100%;height:auto;aspect-ratio:16/9;background:#e5e7eb;border-radius:6px}figcaption{font-size:13px;color:#5e6c7d;padding-top:5px}.warning{background:#fff6e8;color:#92501d;padding:12px;border-radius:8px}.table{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{text-align:right;padding:8px;font-size:13px;border-bottom:1px solid #e0e6eb}th:first-child{text-align:left}@media(max-width:600px){main{padding:8px}.grid{gap:4px}section,article{padding:9px}h3{font-size:12px}.metric,figcaption{font-size:10px}.metric{min-height:60px}}"""
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RelayVSR · 修正源视频4K对照</title><style>{style}</style><main>
<h1>RelayVSR · Tela 与 LightX2V</h1><p>真实 RTX PRO 6000 实验 · 修正 50 层编码器后的自然风光源片 · 10 片 × 2 路原生 X4</p>
<section><h2>实验口径</h2><p>30/30 文件 SHA256/尺寸/帧数/帧率/静音验证通过；10/10 源片自然风光主场景符合提示词描述（不代表真实地理地点拍摄），严格无文字 9/10。原片 1344×768，124 帧 / 24 fps；原生 X4 为 5376×3072，中心裁至 16:9 后 Lanczos 缩放输出 3840×2160。</p><p class="warning">纳米比亚生成片含 BBC 样式伪标识，明确不满足无文字要求；仅用于同源技术对比，未对任一路输入做遮挡或修改。此前错误的 64 层源片及其性能数据未混入本报告。</p>
<p>Tela 批次峰值 {tpeak:,} MiB；LightX2V 批次峰值 {lpeak:,} MiB。第 2–10 片中位时间：Tela 原生 {num(warm_medians["tela_native_s"])} 秒/片；LightX2V 原生+I/O {num(warm_medians["light_native_and_io_s"])} 秒/片。各项计时边界不同，不能把两值当作完全同口径纯模型计算时间。</p>
<p>SSIM：对全部 124 帧将交付 4K 用 Lanczos 降采样到 1344×756，与原片相同 16:9 中心裁剪对齐比较。中位 Tela {medians["tela_source_ssim"]:.6f}，LightX2V {medians["light_source_ssim"]:.6f}。此值仅度量低分辨率源的重投影一致性；没有真实高清参考，不能判定谁更清晰或指定视觉质量冠军。</p><p>每片保留首、中、末帧及中间帧中央 1/4 宽高的同位置放大，原片放大采用最近邻，4K 局部展示采用 Lanczos；仅为静态代表帧，完整动态画质需播放原始 MP4。</p>
<p>附表：<a href="per_video.csv">逐片 CSV</a> · <a href="metrics_summary.json">统计 JSON</a>（ZIP 内同时提供三个 manifest）。</p></section>
<section><h2>逐片计时与一致性</h2><div class="table"><table><thead><tr><th>国家</th><th>Tela 原生 s</th><th>Tela 后处理 s</th><th>Light 原生+I/O s</th><th>Light 后处理 s</th><th>Tela 峰值 MiB</th><th>Light 峰值 MiB</th><th>Tela SSIM</th><th>Light SSIM</th></tr></thead><tbody>{table}</tbody></table></div></section>{"".join(cards)}</main></html>'''
    p=out/"index.html";p.write_text(page,encoding="utf-8")
    assert p.stat().st_size<20_000_000,("HTML exceeds 20MB",p.stat().st_size)
    bundle=out.parent/"relayvsr-corrected-report.zip";tmp=bundle.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(out.iterdir()): z.write(p,p.name)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None and set(z.namelist())=={p.name for p in out.iterdir()}
        for member in z.namelist():
            with z.open(member) as f: assert hashlib.file_digest(f,"sha256").hexdigest()==sha(out/member)
    tmp.replace(bundle)
    print("ARCHIVE",str(bundle),bundle.stat().st_size,sha(bundle),flush=True)
    print("SUMMARY",json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=="__main__": main()

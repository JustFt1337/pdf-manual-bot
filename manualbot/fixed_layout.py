"""Fixed-size Russian page composition with post-erasure background checks."""
import json
import re
from collections import Counter
from pathlib import Path
from PIL import Image
import pymupdf as pdf

from .archive import directory, write
from .archive_layout import FONTS, wrap, draw, SYMBOLS
from .spread_zones import ZONES, DUAL, LITE, TINY

COVERS = {
    'ART 9 SERIES':'СЕРИЯ ART 9','PROFESSIONAL ACTIVE SPEAKERS':'ПРОФЕССИОНАЛЬНЫЕ АКТИВНЫЕ АС',
    'OWNER’S MANUAL':'РУКОВОДСТВО ПОЛЬЗОВАТЕЛЯ','Designed and Engineered by':'Разработка и проектирование',
    'Owner’s Manual':'Руководство пользователя','BEAM MINI Diagram':'Схема BEAM MINI',
    'User Manual':'Руководство пользователя','October 20, 2025':'20 октября 2025 г.',
    'WING, WING COMPACT, WING RACK Firmware 3.1':'WING, WING COMPACT, WING RACK. Прошивка 3.1',
    'WING User Manual':'Руководство пользователя WING','WING Operation Manual':'Руководство пользователя WING',
    '4.2 Fader Sections and Layer Buttons':'4.2 Секции фейдеров и кнопки слоёв',
    'Figure 10: WING COMPACT left fader section':'Рис. 10. Левая секция фейдеров WING COMPACT',
    '5.7 OVERVIEW':'5.7 Обзор (OVERVIEW)',
    'Figure 54: L fader section OVERVIEW screen (WING)':'Рис. 54. Экран OVERVIEW левой секции фейдеров (WING)',
    'Figure 73: MONITORS EQ screen':'Рис. 73. Экран MONITORS EQ',
    'DEBUT 30E Front Panel':'Передняя панель DEBUT 30E','DEBUT 30E Rear Panel':'Задняя панель DEBUT 30E',
    'User Guide v1.0':'Руководство пользователя v1.0','For Soundcraft Ui24R':'Для Soundcraft Ui24R','series':'серия',
}
KEEP = {'English','EN','IT','DE','FR','ES','USA','UK','Español','Français','Deutsch'}


def background(page, scale=1):
    pm=page.get_pixmap(matrix=pdf.Matrix(scale,scale),colorspace=pdf.csRGB,annots=False)
    return Image.frombytes('RGB',(pm.width,pm.height),pm.samples)


def erase(page, boxes):
    for box in boxes:
        inset=min(box.height*.21,2.4)
        page.add_redact_annot(box+(.15,inset,-.15,-inset),fill=False,cross_out=False)
    if boxes:
        page.apply_redactions(images=0,graphics=0)


def plain(image, rect, light):
    # Check enclosed pixels only. Fractional edge pixels can contain cell borders.
    x,y,r,b=rect
    clip=(int(x+.85),int(y+.85),int(r),int(b))
    if clip[2]<=clip[0] or clip[3]<=clip[1]:
        return False
    lo,hi=image.crop(clip).getextrema()
    return (hi-lo < 39 and (hi<188 if light else lo>95))


def sizes(item,box):
    base=min(item['size'],box.height/1.03)
    minimum=min(base,max(3.35,min(6.7,base*.63)))
    return sorted({max(minimum,base*r) for r in (1,.95,.9,.85,.8,.75,.70,.65,.6,.54,.48,.42,.36,.28,.2)},reverse=True)


def lines_for(text, item, box, size, indent=0):
    font=FONTS[item['bold']]
    lines=wrap(text,font,size,box.width-.3,indent)
    if not lines or (len(lines)*1.085-.055)*size>box.height+.04:
        return []
    top=box.y0+min((box.height-(len(lines)*1.085-.055)*size)/2,size*.18)
    result=[]
    for j,line in enumerate(lines):
        x=box.x0+(0 if j else indent)
        y=top+j*size*1.085
        width=font.text_length(line,fontsize=size)
        result.append((pdf.Rect(x,y,x+width,y+size*1.02),line))
    return result


def place(index, item, text, boxes, bounds, image, indent):
    box=boxes[index]
    near=[b for j,b in enumerate(boxes) if j!=index and b.intersects(box+(-5,-4,180,65))]
    light=sum(pdf.sRGB_to_pdf(item['color']))>1.92
    right=min(bounds.x1-1,box.x1+min(80,max(12,box.width*.40)))
    if bounds.width>bounds.height*1.25 and box.x1<bounds.width/2:
        right=min(right,bounds.width/2-5)
    bottom=min(bounds.y1-1,box.y1+min(54,box.height*1.35))
    for other in near:
        if other.x0>=box.x1-.1 and other.y0<box.y1-1 and other.y1>box.y0+1:
            right=min(right,other.x0-1)
        if other.y0>=box.y1-.1 and other.x0<box.x1-1 and other.x1>box.x0+1:
            bottom=min(bottom,other.y0-.65)
    right=max(right,box.x1)
    bottom=max(bottom,box.y1)
    options=[box]
    if right-box.x1>1:
        options.append(pdf.Rect(box.x0,box.y0,right,box.y1))
    if bottom-box.y1>2:
        options.extend([pdf.Rect(box.x0,box.y0,w,bottom) for w in {box.x1,right}])
    for size in sizes(item,box):
        for area in options:
            lines=lines_for(text,item,area,size,indent)
            if not lines:
                continue
            if any(not bounds.contains(r) or not plain(image,r,light) or
                   any((r & b).height>min(1.05,size*.14) and (r & b).width>.55 for b in near if b.intersects(r))
                   for r,_ in lines):
                continue
            if size < item['size']*.8 and len(text)>90:
                alt=flow_around(box,bottom,right,near,image,item,text,indent)
                if alt and alt[0]>size:
                    return alt
            return size,lines
    return flow_around(box, bottom, right, near, image, item, text, indent)


def flow_around(box, bottom, right, near, image, item, text, indent):
    # Wrap each line against the local silhouette of figures and numbered icons.
    from PIL import ImageDraw
    font=FONTS[item['bold']]
    light=sum(pdf.sRGB_to_pdf(item['color']))>1.92
    words=text.translate(SYMBOLS).split()
    if not words:
        return None
    x0=max(0,int(box.x0+.5))
    y0=max(0,int(box.y0+.5))
    x1=min(image.width,int(right+.4))
    y1=min(image.height,int(bottom+.5))
    if x1<=x0 or y1<=y0:
        return None
    area=image.crop((x0,y0,x1,y1))
    base=max(range(256),key=area.histogram().__getitem__)
    if light and base>195 or not light and base<95:
        return None
    mask=area.point(lambda p:255 if abs(p-base)>25 else 0)
    pen=ImageDraw.Draw(mask)
    for b in near:
        pen.rectangle((int(b.x0-x0+.3),int(b.y0-y0+.45),int(b.x1-x0-.3),int(b.y1-y0-.65)),fill=255)
    widths=[font.text_length(w,fontsize=1) for w in words]
    space=font.text_length(' ',fontsize=1)
    for size in sizes(item,box)+[min(item['size']*.55,5.3),min(item['size']*.49,4.6)]:
        k=0
        lines=[]
        top=0
        while top+size*.98<=mask.height and k<len(words):
            y=int(top+.45)
            band=mask.crop((0,y,mask.width,min(mask.height,int(top+size+.5))))
            cols=band.resize((band.width,1),Image.Resampling.BOX).tobytes()
            available=[]
            for m in re.finditer(b'\x00+',cols):
                start=max(m.start(),int(indent) if top<size else 0)
                if m.end()-start>=widths[k]*size+.4:
                    available.append((start,m.end()))
            if not available:
                top+=1
                continue
            left,end=max(available,key=lambda a:a[1]-a[0])
            first=k
            length=0
            while k<len(words) and length+widths[k]*size<=end-left-.25:
                length+=(widths[k]+space)*size
                k+=1
            r=pdf.Rect(x0+left,y0+top,x0+left+length-space*size,y0+top+size)
            lines.append((r,' '.join(words[first:k])))
            top+=size*1.08
        if k==len(words):
            return size,lines
    return None


def native(page, scratch, data):
    boxes=[pdf.Rect(it['box']) for it in data['items']]
    changes={}
    for k,src in data['source'].items():
        value=data.get('ru',{}).get(k,src)
        if data['scan']:
            value=COVERS.get(src,src.replace(' DIMENSIONS',' — ГАБАРИТЫ'))
        if src in {'EQ','TIP','RING','SLEEVE','ANNEAU','POINTE','MANCHON','PUNTA','ANILLO','MALLA'} or re.fullmatch(r'[0-9×]+mm',src):
            continue
        if src=='October 20, 2025':
            value='20.10.2025'
        if src in ('Gate Screen Grab','Compressor Screen Grab'):
            value='Экран GATE' if src.startswith('Gate') else 'Экран COMP'
        if src.startswith('3.1.1: CONTROL') and boxes[int(k)].y0>750:
            value='3.1.1: УПРАВЛЕНИЕ'
        if value!=src and src not in KEEP and value.strip():
            changes[int(k)]=value
    if data['scan'] and data.get('rows') and not changes:
        raise ValueError(f'No mapped text for image page {page.number+1}')
    if not changes:
        return [],[]
    def merge(keys, value=None):
        keys=list(keys)
        if not all(k in changes for k in keys):
            return
        first=keys[0]
        changes[first]=value or ' '.join(changes[k] for k in keys)
        for k in keys[1:]:
            boxes[first] |= boxes[k]
            boxes[k]=pdf.Rect()
            del changes[k]
    # Join continuations split by the PDF's hanging indents and inline symbols.
    digest=data.get('digest')
    n=page.number+1
    if n==4 and digest in ('24c52079720d5cd7','ffe6ef0a0cf8e096'):
        first=1 if digest.startswith('24') else 2
        merge(range(first,5 if first==1 else 12))
        changes[first]=re.sub(r' (?=\d+\.\t)', '\n',changes[first])
    if digest=='08adc6e7916a62d6' and n==29:
        merge(range(24,31))
    if digest=='4387ba726063810f':
        if n==26:
            merge([2,3,4,5,6], 'iOS: Files / On My iPhone / Pulze Editor\nAndroid: Download / Pulze Editor\nЗагрузка. Откройте меню тембра и выберите Upload to Hotone Community. Зарегистрируйтесь и войдите в учётную запись. Загруженные тембры можно скачать в меню Cloud.\nУдаление. В меню тембра выберите Delete.\nПакетная обработка. Нажмите кнопку выбора нескольких тембров для экспорта, загрузки или удаления.')
            merge([11,12])
        if n==31:
            merge([30,31])
    for i in list(changes):
        if i not in changes or i+1 not in changes:
            continue
        a,b=boxes[i],boxes[i+1]
        if a.height>b.height*1.6 and a.contains(b) and abs(a.y1-b.y1)<1.5:
            if data['items'][i]['text'].startswith('■'):
                merge([i,i+1])
            else:
                boxes[i]=pdf.Rect(a.x0,a.y0,a.x1,b.y0)
    starts={}
    directions={}
    badges={}
    for block in page.get_text('dict',flags=pdf.TEXTFLAGS_DICT & ~pdf.TEXT_PRESERVE_IMAGES)['blocks']:
        for line in block.get('lines',[]):
            spans=line['spans']
            if abs(line['dir'][1])>.99:
                directions[tuple(round(x) for x in line['bbox'])]=270 if line['dir'][1]>0 else 90
            if len(spans)>1 and spans[0]['text'].strip().isdigit() and spans[1]['bbox'][0]-spans[0]['bbox'][2]>2:
                badges[round(line['bbox'][1])]=spans[0]
            if any(s['text'].strip() for s in line['spans']):
                starts.setdefault(round(line['bbox'][1],1),[]).append(line['bbox'][0])
    candidates=[i for i in changes if boxes[i].width>1 and boxes[i].height>1]
    vertical={}
    marks={}
    erase(scratch,[boxes[i] for i in candidates])
    image=background(scratch).convert('L')
    plans={}
    occupied=boxes.copy()
    if digest=='4387ba726063810f' and n==26:
        # Keep the original three action icons, with their own text to the right.
        paragraphs = [(2,158,157,970,217,'iOS: Files / On My iPhone / Pulze Editor\nAndroid: Download / Pulze Editor'),
            (3,232,254,980,369,'Загрузка. В меню тембра выберите Upload to Hotone Community. Зарегистрируйтесь и войдите в учётную запись. Загруженные тембры можно скачать в меню Cloud.'),
            (4,232,382,960,412,'Удаление. В меню тембра выберите Delete.'),
            (5,232,445,980,517,'Выберите несколько тембров для пакетного экспорта, загрузки или удаления.')]
        for j,x,y,r,b,txt in paragraphs:
            occupied[j]=pdf.Rect(x,y,r,b)
            changes[j]=txt
            if j not in candidates:
                candidates.append(j)
    if digest=='4387ba726063810f' and n==1:
        changes[2]='HOTONE PULZE JR. Руководство'
    if digest=='2b0f327368438717' and n==42:
        changes[5]='ОБЩИЕ'
    if digest=='2b0f327368438717' and n==1:
        data['items'][1]['color']=0xbbbbbb
    for i in candidates:
        b=occupied[i]
        if digest=='d9de7274e5cb094f' and n in (24,25,26,32) and i==2:
            b=occupied[i]=pdf.Rect(398,b.y0+2,539,b.y1)
        if digest=='d9de7274e5cb094f' and n in (78,81) and i==14:
            # Invisible source placeholder below the opaque screenshot.
            continue
        if not data['items'][i]['horizontal']:
            rotate=directions.get(tuple(round(x) for x in b))
            if rotate:
                font=FONTS[data['items'][i]['bold']]
                value=changes[i].translate(SYMBOLS)
                end=min([q.y0-1 for q in occupied if q.y0>b.y1 and q.x0<b.x1 and q.x1>b.x0]+[page.rect.y1-3,b.y1+50])
                size=min(data['items'][i]['size'],b.width*.87,(end-b.y0)/max(.01,font.text_length(value,fontsize=1)))
                if size>=3:
                    vertical[i]=(rotate,size,value)
                    plans[i]=(size,[(pdf.Rect(b.x0,b.y0,b.x1,b.y0+size*font.text_length(value,fontsize=1)),value)])
            continue
        first=min((x for x in starts.get(round(b.y0,1),[]) if b.x0-.1<=x<b.x1),default=b.x0)
        indent=first-b.x0 if first-b.x0>3 else 0
        if digest=='4387ba726063810f' and n==26:
            indent=0
        mark=badges.get(round(b.y0))
        text=changes[i]
        if mark and b.x0-1<=mark['bbox'][0]<b.x0+12 and text.startswith(mark['text'].strip()+' '):
            marks[i]=mark
            text=text.split(' ',1)[1]
            indent=mark['bbox'][2]-b.x0+7
        bounds=pdf.Rect(page.rect)
        if digest=='d9de7274e5cb094f' and b.y0<50 and b.x0>200:
            bounds.x1=551
            occupied[i]=pdf.Rect(b.x0,b.y0,min(b.x1,550),b.y1)
        layout=place(i,data['items'][i],text,occupied,bounds,image,indent)
        if layout:
            plans[i]=layout
            reserved=pdf.Rect(b)
            for r,_ in layout[1]:
                reserved |= r
            occupied[i]=reserved
    erase(page,[boxes[i] for i in plans if not boxes[i].is_empty])
    records=[]
    for i,(size,lines) in plans.items():
        item=data['items'][i]
        if i in vertical:
            rotation,fs,value=vertical[i]
            box=boxes[i]
            point=(box.x1-fs*.83,box.y0) if rotation==270 else (box.x0+fs*.83,box.y1)
            name='FixedVB' if item['bold'] else 'FixedV'
            page.insert_font(fontname=name,fontbuffer=FONTS[item['bold']].buffer)
            page.insert_text(point,value,rotate=rotation,fontname=name,fontsize=fs,color=pdf.sRGB_to_pdf(item['color']))
            records.append([i,round(fs,2),[list(lines[0][0])]])
            continue
        if i in marks:
            mark=marks[i]
            draw(page,*mark['origin'],mark['text'],mark['size'],True,pdf.sRGB_to_pdf(mark['color']),True)
        for r,line in lines:
            draw(page,r.x0,r.y0+size*.81,line,size,item['bold'],pdf.sRGB_to_pdf(item['color']),True)
        records.append([i,round(size,2),[list(r) for r,_ in lines]])
    return records,[(i,changes[i]) for i in changes if i not in plans
                    and not (digest=='d9de7274e5cb094f' and n in (78,81) and i==14)]

def cells(page, digest, n, data, image, scale):
    if not ((digest==DUAL and n>=13) or (digest==LITE and n in (14,19))):
        return []
    rects=sorted(set(tuple(round(x/scale,2) for x in g['rect']) for g in page.get_cdrawings() if g['type']=='fs'))
    entries=[]
    if (digest,n) in ((DUAL,13),(DUAL,14),(LITE,14)):
        if n==13:
            desc=['Описание']+[row.split(' — ',1)[1] for row in data['rows'][15:]]
            targets=[r for r in rects if 97<r[2]-r[0]<99]
        else:
            rows=data['rows'][:43] if digest==DUAL else data['rows'][16:45]
            desc=[row.split('|')[-1].strip() for row in rows]
            targets=[r for r in rects if 97<r[2]-r[0]<99] if digest==DUAL else [r for r in rects if r[2]-r[0]>190]
        if len(desc)!=len(targets):
            raise ValueError('Cell count mismatch')
        entries.extend(zip(targets,desc))
    headers={
        (DUAL,13):[(326,27.14,['Модуль','№','Модель'])],
        (DUAL,14):[(11,11.2,['Модуль','№','Модель']),(326,27.14,['Жанр','№','Рисунок','BPM','Размер'])],
        (DUAL,15):[(10,11.2,['Жанр','№','Рисунок','BPM','Размер']),(326,27.14,['№','Пресет','Канал','PC'])],
        (DUAL,16):[(11,11.2,['№','Пресет','Канал','PC']),(326,27.14,['Модуль','№','Модель','Вкл/выкл','Канал','CC','Знач.'])],
        (DUAL,17):[(11,11.2,['Модуль','№','Модель','Вкл/выкл','Канал','CC','Знач.'])],
        (DUAL,18):[(11,11.2,['Модуль','№','Модель','Вкл/выкл','Канал','CC','Знач.'])],
        (LITE,14):[(331,38.98,['Модуль','№','Модель'])],
        (LITE,19):[(16,21,['№','Пресет','Канал','PC']),(331,21,['№','Пресет','Канал','PC'])]}
    for start,y,values in headers.get((digest,n),[]):
        row=[r for r in rects if start<=r[0]<start+290 and abs(r[1]-y)<.04 and r[3]-r[1]<8]
        entries.extend(zip(row,values))
    records=[]
    for i,(rect,text) in enumerate(entries):
        b=pdf.Rect(*(x*scale for x in rect))+(.23,.23,-.23,-.23)
        colors=image.crop(tuple(round(v*2) for v in b)).getcolors(100000)
        fill=tuple(c/255 for c in max(colors)[1])
        page.draw_rect(b,color=None,fill=fill)
        bold=text in {'Модуль','№','Модель','Описание','Пресет','Канал','Жанр','Размер','Рисунок','Знач.','Вкл/выкл','CC','BPM','PC'}
        size=min(4*scale,b.height*.80)
        while size>1:
            lines=wrap(text,FONTS[bold],size,b.width-.8)
            if lines and len(lines)*1.06*size<=b.height:
                break
            size*=.95
        if not lines:
            raise ValueError('Cell overflow')
        positions=[]
        y=b.y0+(b.height-len(lines)*size*1.06)/2
        for line in lines:
            w=FONTS[bold].text_length(line,fontsize=size)
            x=b.x0+(b.width-w)/2
            draw(page,x,y+size*.82,line,size,bold,(.1,.1,.1),True)
            positions.append([x,y,x+w,y+size])
            y+=size*1.06
        records.append([1000+i,round(size,3),positions])
    return records


def spread(page, folder, n, data):
    zones=ZONES.get(folder.name,{}).get(n,[])
    path=folder/f'{n:04}.zones'
    answers=json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    scale=page.rect.width/630
    image=background(page,2)
    records=[]
    boxes=[]
    images=[pdf.Rect(im['bbox']) for im in page.get_image_info() if pdf.Rect(im['bbox']).get_area()<page.rect.get_area()*.65]
    for i,zone in enumerate(zones):
        box=pdf.Rect(*(v*scale for v in zone[:4]))
        title=len(zone)>4
        text=zone[-1] if title else answers[str(i)]
        if any((box & b).get_area()>box.get_area()*.035 for b in images):
            raise ValueError(f'Check image {n} zone {i}')
        if any((box & b).get_area()>1 for b in boxes):
            raise ValueError(f'Check zones {n} zone {i}')
        boxes.append(box)
        color=(255,255,255)
        colors=image.crop(tuple(round(x*2) for x in box)).getcolors(200000)
        if colors:
            color=max(colors)[1]
        fill=tuple(c/255 for c in color)
        ink=(.12,.11,.11) if sum(fill)>1.55 else (1,1,1)
        if title and n==1 and folder.name in (DUAL,TINY):
            fill=(.19,.155,.15)
            ink=(1,1,1)
        icons=[b for b in images if (b&box).get_area()>1 and b.width<10*scale]
        patches=[page.get_pixmap(clip=r,matrix=pdf.Matrix(4,4)).tobytes('png') for r in icons]
        height=box.height
        maxsize=(min(8.7,height/scale*.79) if title else (6.1 if folder.name!=DUAL else 5.2))*scale
        if n==1:
            maxsize=min(maxsize,5.6*scale)
        for step in range(60):
            size=maxsize*(.96**step)
            rows=[]
            for para in text.splitlines():
                if not para.strip():
                    continue
                bold=title or len(para)<35 and not para.endswith(('.',','))
                lines=wrap(para,FONTS[bold],size,box.width-1.1-(len(patches)*7*scale if patches else 0))
                if not lines:
                    rows=[]
                    break
                for j,line in enumerate(lines):
                    rows.append((line,bold,j==0))
            if rows and size*sum(1.13+.19*start for _,_,start in rows)-.22*size<=height:
                break
        if not rows:
            raise ValueError('Invalid zone')
        page.draw_rect(box,color=None,fill=fill,overlay=True)
        if patches:
            for j,patch in enumerate(patches):
                side=6*scale
                end=box.x1-j*(side+scale)
                page.insert_image(pdf.Rect(end-side,box.y0,end,box.y0+side),stream=patch)

        y=box.y0
        if title:
            y+=(height-size*sum(1.13+.19*start for _,_,start in rows)+.22*size)/2
        lines=[]
        for j,(line,bold,start) in enumerate(rows):
            if start and j:
                y+=size*.19
            w=FONTS[bold].text_length(line,fontsize=size)
            x=box.x0+((box.width-w)/2 if title else .45)
            draw(page,x,y+size*.83,line,size,bold,ink,True)
            lines.append([x,y,x+w,y+size*1.03])
            y+=size*1.13
        records.append([i,round(size,3),lines])
    records.extend(cells(page,folder.name,n,data,image,scale))
    return records,[]


def build_fixed(src, cache, out):
    folder=directory(src, cache)
    report=[]
    with pdf.open(src) as doc,pdf.open(src) as scratch:
        links=[p.get_links() for p in doc]
        for n,page in enumerate(doc,1):
            data=json.loads((folder/f'{n:04}.json').read_text(encoding='utf8'))
            data['digest']=folder.name
            if not data.get('done'):
                raise ValueError(f'Incomplete page {n}')
            if n in ZONES.get(folder.name,{}) or (folder.name==LITE and n==19):
                records,miss=spread(page,folder,n,data)
            else:
                records,miss=native(page,scratch[n-1],data)
            report.append(dict(page=n,blocks=records,miss=miss))
        for i,group in enumerate(links):
            page=doc[i]
            live=Counter((k.get('page'),k.get('uri')) for k in page.get_links())
            for link in group:
                key=link.get('page'),link.get('uri')
                if live[key]:
                    live[key]-=1
                    continue
                if link['kind']==pdf.LINK_NAMED and link.get('page',-1)>=0:
                    point=link.get('to',pdf.Point(0,0))
                    point=point*doc[link['page']].transformation_matrix if point.y else pdf.Point(0,0)
                    link=dict(kind=pdf.LINK_GOTO,page=link['page'],to=point,**{'from':link['from']})
                page.insert_link(link)
        out.parent.mkdir(parents=True,exist_ok=True)
        tmp=out.with_suffix('.part.pdf')
        doc.save(tmp,garbage=3,deflate=True)
    with pdf.open(src) as original,pdf.open(tmp) as final:
        for a,b in zip(original,final,strict=True):
            lines=[]
            for key,_,rects in report[a.number]['blocks']:
                for rect in rects:
                    r=pdf.Rect(rect)
                    if not a.rect.contains(r):
                        raise ValueError(f'Text outside page {a.number+1}')
                    lines.append((r,key))
            lines.sort(key=lambda t:t[0].y0)
            for idx,(r,key) in enumerate(lines):
                for other,j in lines[idx+1:]:
                    if other.y0>=r.y1:
                        break
                    if j!=key and (other&r).get_area()>.08*min(r.get_area(),other.get_area()):
                        raise ValueError(f'Overlapping blocks {key}, {j} on page {a.number+1}')
            if a.rect!=b.rect:
                raise ValueError('Page dimensions changed')
            def targets(p):
                return Counter((link.get('page'),link.get('uri')) for link in p.get_links())
            if targets(a)!=targets(b):
                raise ValueError(f'Link mismatch on page {a.number+1}')
    tmp.replace(out)
    write(folder/'fixed.layout',report)
    return report

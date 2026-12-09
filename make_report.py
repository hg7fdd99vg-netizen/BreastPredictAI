from pathlib import Path
import json
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from xml.sax.saxutils import escape

ROOT=Path(__file__).resolve().parent
import os
os.chdir(ROOT)
# Sistem fontu kullanılır; font dosyaları projeye eklenmez.
font_options=[('/System/Library/Fonts/Supplemental/Arial.ttf','/System/Library/Fonts/Supplemental/Arial Bold.ttf'),('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'),('C:/Windows/Fonts/arial.ttf','C:/Windows/Fonts/arialbd.ttf')]
for normal,bold in font_options:
    if Path(normal).exists() and Path(bold).exists(): break
else: raise RuntimeError('Türkçe karakter destekli Arial veya DejaVu Sans sistem fontu bulunamadı.')
pdfmetrics.registerFont(TTFont('Body',normal)); pdfmetrics.registerFont(TTFont('Bold',bold)); pdfmetrics.registerFontFamily('Body',normal='Body',bold='Bold')
navy=colors.HexColor('#17344b'); teal=colors.HexColor('#176c68'); gray=colors.HexColor('#53616d')
styles={'p':ParagraphStyle('p',fontName='Body',fontSize=10,leading=15,spaceAfter=8,textColor=navy), 'h':ParagraphStyle('h',fontName='Bold',fontSize=15,leading=19,spaceBefore=9,spaceAfter=8,textColor=teal), 'title':ParagraphStyle('title',fontName='Bold',fontSize=23,leading=29,spaceAfter=12,textColor=navy), 'small':ParagraphStyle('small',fontName='Body',fontSize=8.5,leading=12,spaceAfter=7,textColor=gray), 'cap':ParagraphStyle('cap',fontName='Body',fontSize=8.5,leading=12,alignment=TA_CENTER,spaceAfter=8,textColor=gray)}
s=[]
def p(t,style='p'): s.append(Paragraph(t,styles[style]))
def h(t): p(t,'h')
def page(): s.append(PageBreak())
def table(rows,widths):
    t=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT'); t.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'Body'),('FONTNAME',(0,0),(-1,0),'Bold'),('FONTSIZE',(0,0),(-1,-1),8.3),('BACKGROUND',(0,0),(-1,0),navy),('TEXTCOLOR',(0,0),(-1,0),colors.white),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#edf3f5'),colors.white]),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),('LINEBELOW',(0,-1),(-1,-1),.5,gray)])); s.append(t); s.append(Spacer(1,10))
def img(path,w,hgt):
    if Path(path).exists():
        im=Image(path); ratio=min(w/im.imageWidth,hgt/im.imageHeight); im.drawWidth=im.imageWidth*ratio; im.drawHeight=im.imageHeight*ratio; s.append(im)

def pct(x): return f'%{100*x:.2f}'.replace('.',',')
def num(x): return f'{x:.4f}'.replace('.',',')
cv=pd.read_csv('results/models/cv_results.csv'); j=json.loads(Path('results/models/summary.json').read_text()); m=j['test']; c=j['confusion']; winner=j['winner']; w=cv.iloc[0]; df=pd.read_csv('data/breast_cancer.csv'); tr=pd.read_csv('data/train.csv'); te=pd.read_csv('data/test.csv'); corr=tr.corr()['diagnosis'].drop('diagnosis'); corr=corr.reindex(corr.abs().sort_values(ascending=False).index)
# Sayfa 1
p('İSTİNYE ÜNİVERSİTESİ  /  YAZ332','small'); p('Makine Öğrenmesi Prensipleri | Dönem Projesi','small'); s.append(Spacer(1,18)); p('Makine öğrenmesi ile meme tümörlerinin malign ve benign olarak sınıflandırılması','title'); p('BreastPredict AI • Teknik proje raporu','h'); p('Mehmet Arda Sancak | Aralık 2026','small'); s.append(Spacer(1,8))
h('1. Giriş'); p('Meme kitlelerinin benign ve malign olarak ayrılması tanısal değerlendirmede önemlidir. İnce iğne aspirasyonu (FNA) örneklerinin dijital görüntülerinden çıkarılan hücre çekirdeği özellikleri, sayısal sınıflandırma için bir temel sağlar. Bu projede Wisconsin Diagnostic Breast Cancer (WDBC) veri seti kullanılarak beş denetimli öğrenme algoritması karşılaştırılmış ve seçilen model bir web uygulamasına dönüştürülmüştür. Hedef, eğitim amaçlı bir sınıflandırma prototipi geliştirmektir; sistem klinik tanının yerine geçmez.')
h('2. Literatür araştırması'); p('Wolberg ve arkadaşları (1995), FNA örneklerinin bilgisayarlı değerlendirilmesinde 569 olguyla geliştirilen tanı sisteminin öngörülen doğruluğunu %97 olarak bildirmiştir [1]. Bu çalışma, projenin veri kaynağı ve morfolojik özellikleri açısından temel oluşturmaktadır.')
p('Aamir ve arkadaşları (2022), meme kanseri sınıflandırmasında rastgele orman, destek vektör makinesi, gradyan artırma ve sinir ağı gibi yöntemleri incelemiş; çok katmanlı algılayıcıyla %99,12 doğruluk bildirmiştir [2]. Bu sonuç, ön işleme ve algoritma seçiminin önemini gösteren bir örnektir.')
p('Manir ve Deshpande (2024), WDBC üzerinde KNN ile %94,71, PCA sonrasında %95,29 test doğruluğu bildirmiştir [3]. Bu proje de KNN ve alternatif algoritmaları karşılaştırmakta, ancak başlangıçta tüm 30 özelliği korumaktadır. Çalışmaların bölme ve değerlendirme protokolleri farklı olduğundan oranların doğrudan üstünlük kanıtı olarak yorumlanması uygun değildir.')
# Sayfa 2
page(); h('3. Veri seti ve veri analizi'); p('WDBC, meme kitlesinden FNA ile elde edilen dijital görüntülerdeki çekirdek özelliklerini içeren açık erişimli bir veri setidir [4]. Veri, scikit-learn load_breast_cancer işleviyle yüklenmiştir. On temel morfolojik özelliğin ortalama, standart hata ve en büyük üç ölçümün ortalaması olmak üzere 30 sayısal girdisi vardır. Kimlik alanı modelde yer almaz. Hedef değişken 0 = benign, 1 = malign olarak kodlanmıştır.')
table([['Veri grubu','Benign','Malign','Toplam'],['Tümü',str((df.diagnosis==0).sum()),str((df.diagnosis==1).sum()),str(len(df))],['Eğitim',str((tr.diagnosis==0).sum()),str((tr.diagnosis==1).sum()),str(len(tr))],['Test',str((te.diagnosis==0).sum()),str((te.diagnosis==1).sum()),str(len(te))]],[151,91,91,91]); p(f'Toplam {int(df.isna().sum().sum())} eksik hücre, {int(df.drop(columns="diagnosis").duplicated().sum())} tekrarlanan özellik satırı tespit edilmiştir. Benign oranı {pct((df.diagnosis==0).mean())}, malign oranı {pct((df.diagnosis==1).mean())}. Sınıf dengesi tam değildir; yapay örnekleme uygulanmamıştır.')
img('results/eda/class_distribution.png',300,205); p('Şekil 1. Tüm veri setindeki sınıf dağılımı.','cap')
p('Veri, tanı oranları korunarak %80 eğitim ve %20 test olarak ayrılmıştır (random_state=42). Ayrıntılı EDA yalnızca eğitim verisi üzerinde yapılmıştır. Aykırı ölçümler klinik anlam taşıyabileceğinden silinmemiştir. Eksik veri bulunmadığı için doldurma yapılmamıştır.')
# Sayfa 3
page(); h('3. Veri seti ve veri analizi (devam)'); p('Eğitim verisinde ölçüm ölçekleri belirgin biçimde farklıdır. Alan, yarıçap ve çevre ölçümleri ile pürüzsüzlük gibi küçük sayısal aralığa sahip ölçümler karşılaştırıldığında standardizasyon gereksinimi ortaya çıkmaktadır.')
rows=[['Özellik','Minimum','Maksimum','Ortalama']]
for f in ['mean area','mean smoothness','mean radius','mean texture']:
    rows.append([f,format(tr[f].min(),'.5g'),format(tr[f].max(),'.5g'),format(tr[f].mean(),'.5g')])
table(rows,[155,90,90,89]); p('Tanı ile en güçlü Pearson korelasyonları: '+', '.join(f'{k} (r={num(v)})' for k,v in corr.head(4).items())+'. Korelasyon nedensellik veya bağımsız değişken önemi kanıtı değildir.')
img('results/eda/target_correlation.png',430,285); p('Şekil 2. Eğitim verisinde tanı ile en güçlü korelasyona sahip 10 özellik.','cap')
x=tr.drop(columns='diagnosis'); p(f'Ortalama yarıçap ile ortalama çevre arasındaki Pearson korelasyonu {num(x["mean radius"].corr(x["mean perimeter"]))} olup yüksek ilişkili girdiler bulunduğunu göstermektedir. Düzenlileştirme içeren bir model bu nedenle anlamlı bir alternatiftir. EDA histogramları, kutu grafikleri, korelasyon matrisi ve tanımlayıcı istatistikler results/eda dizininde saklanır.')
# Sayfa 4
page(); h('4. Model seçiminin gerekçesi'); p('Ölçek farklılıkları nedeniyle lojistik regresyon, RBF çekirdekli SVM ve KNN için StandardScaler kullanılmıştır. Ağaç tabanlı modellerde ölçekleme uygulanmamıştır. Dönüşümler Pipeline içinde yalnızca ilgili eğitim katında öğrenilerek bilgi sızıntısı önlenmiştir. Güçlü tanı korelasyonları doğrusal bir temel modeli, olası doğrusal olmayan ilişkiler SVM ve ağaçları, yerel örnek benzerlikleri ise KNN yöntemini değerlendirmeyi gerekçelendirmiştir.')
p('455 eğitim örneği üzerinde aynı beş katlı tabakalı çapraz doğrulama (shuffle=True, random_state=42) uygulanmıştır. Seçim ölçütü malign sınıf F1 skoru olup eşitlik halinde duyarlılık, ardından ROC-AUC kullanılmıştır. Test verisi model seçiminde kullanılmamıştır.')
rows=[['Model','Doğr.','Duy.','Özg.','F1','AUC']]
for _,r in cv.iterrows(): rows.append([r.model]+[num(r[k]) for k in ['accuracy','sensitivity','specificity','f1','auc']])
table(rows,[139,57,57,57,57,57]); p(f'Seçilen model: <b>{escape(winner)}</b>. Ortalama F1 {num(w.f1)} (katlar arası SS: {num(w.f1_sd)}); ortalama duyarlılık {num(w.sensitivity)}. Seçim bu deneyde kullanılan sabit hiperparametreler için geçerlidir; kapsamlı hiperparametre araması yapılmamıştır.')
h('5. Model ve eğitim süreci'); p('Lojistik regresyon, girdilerin ağırlıklı doğrusal birleşimini sigmoid fonksiyonuyla olasılık skoruna dönüştürür: p = 1 / (1 + exp(-z)), z = b + w·x. L2 düzenlileştirme, ağırlıkların aşırı büyümesini sınırlar. RBF-SVM sınıf sınırını çekirdek yöntemiyle öğrenir; KNN en yakın örneklerin oyunu kullanır. Karar ağacı özellik eşikleriyle dallanır, rastgele orman birçok ağacın kararını birleştirir.')
p('Hiperparametreler: LR C=1, max_iter=5000 (varsayılan L2); SVM C=1, gamma=scale, RBF, probability=True; RF 200 ağaç; KNN k=5; DT max_depth=5. Rastgele bileşenlerde seed=42. Seçimden sonra kazanan model 455 örneğin tamamında yeniden eğitilmiş ve pipeline olarak Joblib ile kaydedilmiştir.')
p(f'Çalıştırma ortamı: Python {j["python"]}, scikit-learn {j["sklearn"]}.','small')
# Sayfa 5
page(); h('6. Deneyler ve sonuçlar'); p(f'Nihai {escape(winner)} modeli {len(te)} test örneğinde değerlendirilmiştir. Malign sınıf pozitif kabul edilmiştir. Doğruluk tüm doğru sınıfların oranı, duyarlılık TP/(TP+FN), özgüllük TN/(TN+FP), kesinlik TP/(TP+FP), F1 kesinlik ve duyarlılığın harmonik ortalamasıdır. ROC-AUC farklı eşiklerde ayrım gücünü özetler.')
table([['Performans ölçütü','Test değeri'],*[[n,pct(m[k]) if k!='auc' else num(m[k])] for n,k in [('Doğruluk','accuracy'),('Duyarlılık','sensitivity'),('Özgüllük','specificity'),('Kesinlik','precision'),('F1 skoru','f1'),('ROC-AUC','auc')]]],[270,154]); p(f'Karmaşıklık matrisi: TN={c["tn"]}, FP={c["fp"]}, FN={c["fn"]}, TP={c["tp"]}. {c["fn"]} malign örnek benign olarak sınıflandırılmıştır. Bu hata türü klinik değerlendirme açısından özellikle önemlidir; yüksek doğruluk tek başına güvenli kullanım kanıtı değildir.')
# images side-by-side
ims=[]
for fn in ['confusion_matrix.png','roc_curve.png']:
    im=Image('results/models/'+fn); im.drawWidth=205; im.drawHeight=164; ims.append(im)
s.append(Table([ims],colWidths=[212,212])); p('Şekil 3. Test karmaşıklık matrisi ve ROC eğrisi.','cap')
p('Uygulama Streamlit ile geliştirilmiştir. Kullanıcı 30 morfolojik girdiyi düzenleyebilir veya eğitim verisinden örnek seçebilir. Kaydedilen pipeline sınıf tahminini ve malign model skorunu üretir. Skor klinik risk olasılığı olarak yorumlanmamalıdır. Uygulamanın yerel çalışması tanıtım videosunda gösterilecektir.')
# Sayfa 6
page(); h('7. Sonuç ve kaynakça'); p(f'Bu projede WDBC verisiyle beş denetimli algoritma karşılaştırılmış ve {escape(winner)} seçilmiştir. Bağımsız ayrılmış test bölümünde doğruluk {pct(m["accuracy"])}, F1 skoru {pct(m["f1"])} ve duyarlılık {pct(m["sensitivity"])} bulunmuştur. Sonuçlar morfolojik özelliklerin sınıflandırma için yararlı olduğunu desteklemektedir. Literatürde bildirilen yüksek performanslarla genel olarak uyumlu olmakla birlikte farklı veri ayırma ve doğrulama yöntemleri nedeniyle doğrudan üstünlük sonucu çıkarılamaz.')
p('Kısıtlar: tarihsel ve tek veri kaynağı, sınırlı örnek sayısı, harici doğrulamanın olmaması, sabit hiperparametreler, klinik kalibrasyon ve klinik iş akışı değerlendirmesinin bulunmaması. Gelecekte harici veriyle doğrulama, iç içe çapraz doğrulama ile hiperparametre seçimi, klinik açıdan uygun eşiklerin değerlendirilmesi ve kalibrasyon analizi yapılabilir.')
h('Kaynakça (IEEE)');
for ref in ['[1] W. H. Wolberg, W. N. Street, D. M. Heisey ve O. L. Mangasarian, “Computerized breast cancer diagnosis and prognosis from fine-needle aspirates,” Archives of Surgery, c. 130, s. 511–516, 1995. doi: 10.1001/archsurg.1995.01430050061010.','[2] S. Aamir ve ark., “Predicting Breast Cancer Leveraging Supervised Machine Learning Techniques,” Computational and Mathematical Methods in Medicine, 2022, 5869529. doi: 10.1155/2022/5869529.','[3] S. B. Manir ve P. Deshpande, “Critical Risk Assessment, Diagnosis, and Survival Analysis of Breast Cancer,” Diagnostics, c. 14, no. 10, 984, 2024. doi: 10.3390/diagnostics14100984.','[4] W. Wolberg, O. Mangasarian, N. Street ve W. Street, Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository, 1995. doi: 10.24432/C5DW2B. CC BY 4.0.']:
    p(ref,'small')
h('Kullanılan Yapay Zekâ Araçları'); p('OpenAI ChatGPT; proje planlaması, literatür araştırması, Python kodlarının oluşturulması, istatistiksel çıktıların yorumlanması, Streamlit arayüzü ve rapor metninin hazırlanmasında kullanılmıştır. Sayısal sonuçlar Python kodunun gerçek çalıştırma çıktılarından otomatik olarak rapora aktarılmıştır. Model eğitimi ve performans değerlendirmeleri yerel Python ortamında gerçekleştirilmiş, uygulamanın çalışabilirliği örnek veri girişleriyle test edilmiştir.')
def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor('#c8d7dc')); canvas.line(48,40,547,40); canvas.setFont('Body',8); canvas.setFillColor(gray); canvas.drawString(48,27,'BreastPredict AI | YAZ332'); canvas.drawRightString(547,27,str(doc.page))
SimpleDocTemplate('rapor.pdf',pagesize=A4,leftMargin=48,rightMargin=48,topMargin=44,bottomMargin=55,title='BreastPredict AI - YAZ332 Proje Raporu',author='Mehmet Arda Sancak').build(s,onFirstPage=footer,onLaterPages=footer)
print('rapor.pdf olusturuldu.')

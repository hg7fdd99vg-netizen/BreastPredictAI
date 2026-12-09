from pathlib import Path
import json
import math
import joblib
import pandas as pd
import streamlit as st
import sklearn

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='BreastPredict AI',page_icon='🔬',layout='wide')
st.title('BreastPredict AI')
st.subheader('Meme kitlelerinin malign / benign sınıflandırılması')
st.warning('Yalnızca eğitim ve araştırma amaçlıdır. Klinik tanı, tarama veya tedavi kararı için kullanılmaz.')
@st.cache_resource
def load_model():
    return joblib.load(ROOT/'models/best_model.joblib')
try:
    bundle=load_model()
    examples=json.loads((ROOT/'results/models/demo_examples.json').read_text())
except (FileNotFoundError,ValueError) as e:
    st.error('Önce terminalde python train_models.py çalıştırılmalıdır.'); st.stop()
if bundle['sklearn']!=sklearn.__version__:
    st.warning('Model ve scikit-learn sürümleri farklı. Modeli bu ortamda tekrar eğitin.')
model=bundle['model']; names=bundle['features']
st.caption('Model: '+bundle['name']+' | 30 sayısal hücre çekirdeği özelliği | Malign = 1')
labels={'radius':'Yarıçap','texture':'Doku','perimeter':'Çevre','area':'Alan','smoothness':'Pürüzsüzlük','compactness':'Kompaktlık','concavity':'Konkavlık','concave points':'Konkav noktalar','symmetry':'Simetri','fractal dimension':'Fraktal boyut'}
mode=st.radio('Girdi yöntemi',['Benign eğitim örneği','Malign eğitim örneği','Manuel giriş'],horizontal=True)
base=examples[1 if mode=='Malign eğitim örneği' else 0]['values']
train=pd.read_csv(ROOT/'data/train.csv')
if mode!='Manuel giriş':
    st.caption('Hazır örnek eğitim verisinden alınmıştır; bağımsız test değildir. Değerleri düzenleyebilirsiniz.')
else:
    st.caption('Başlangıç değerleri benign eğitim örneğinden alınır. 30 özelliğin tamamını uygun ölçüm değerleriyle değiştirin.')
values={}
with st.form('predict'):
    cols=st.columns(3)
    for group,col in zip(['mean','error','worst'],cols):
        with col:
            st.markdown('**'+{'mean':'Ortalama','error':'Standart hata','worst':'En büyük üç değerin ortalaması'}[group]+'**')
            for feature in names:
                belongs=feature.startswith(group+' ') if group!='error' else feature.endswith(' error')
                if not belongs: continue
                stem=feature[5:] if group=='mean' else feature[6:] if group=='worst' else feature[:-6]
                values[feature]=st.number_input(labels.get(stem,stem),value=float(base[feature]),format='%.6f',step=0.0001,key=mode+'_'+feature,help=feature)
    submitted=st.form_submit_button('Sınıflandır',type='primary')
if submitted:
    if not all(math.isfinite(v) and v>=0 for v in values.values()):
        st.error('Tüm değerler sonlu ve negatif olmayan sayılar olmalıdır.'); st.stop()
    outside=[f for f in names if values[f]<train[f].min() or values[f]>train[f].max()]
    if outside: st.warning('Bazı değerler eğitim verisinin gözlenen aralığı dışında: '+', '.join(outside))
    row=pd.DataFrame([[values[f] for f in names]],columns=names)
    pred=int(model.predict(row)[0]); p=float(model.predict_proba(row)[0,list(model.classes_).index(1)])
    st.markdown('### Model çıktısı')
    st.info('Tahmin edilen sınıf: '+('Malign' if pred==1 else 'Benign'))
    st.metric('Malign sınıfı model skoru',f'%{100*p:.2f}')
    st.progress(p)
    st.caption('Skor klinik risk olasılığı değildir. Modelin sınıf kararı ile olasılık skoru bazı algoritmalarda farklı eşik davranışı gösterebilir.')

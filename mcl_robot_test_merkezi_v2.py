"""Robotiğe Giriş - Monte Carlo Lokalizasyonu / Robot Test Merkezi.
Çalıştırma: python mcl_robot_test_merkezi_v2.py
Gerekli: numpy, matplotlib. Öğretmenin ray_cast_batch fonksiyonu aynen korunmuştur.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle, FancyBboxPatch
from matplotlib.collections import LineCollection
from matplotlib.transforms import Affine2D
from matplotlib.widgets import Slider, Button, CheckButtons

# 1. ÖZGÜN HARİTA VE HAZIR IŞIN İZLEME
MAP_SIZE = 20.0
NUM_RAYS = 24
MAX_RANGE = 15.0
RAY_ANGLES = np.linspace(0, 2 * np.pi, NUM_RAYS, endpoint=False)
NUM_PARTICLES = 600
SENSOR_SIGMA = 1.1
MOTION_NOISE = [0.06, 0.04]
FILTER_SEED = 116  # İki hipotezi gösteren tekrar edilebilir deney tohumu
WORLD_SEED = 123   # Robot hareketi ve ölçümü, parçacık sayısından bağımsız
INJECTION_RATE = 0.02

# İki eş geometrili koridor: y=2..6 ve y=12..16. Duvarlar erken görüşü engeller.
BASE_WALLS = np.array([[0,0,20,0], [20,0,20,20], [20,20,0,20], [0,20,0,0],
                       [0,2,16,2], [0,6,16,6], [0,12,16,12], [0,16,16,16]], dtype=float)
# İki aynı park sırası; A koridoru çıkışının üstündeki ek robot simetriyi bozar.
EXTRA_ROBOT = np.array([16.3,6.9])
EMPTY_PARK = EXTRA_ROBOT + [0,10]
PARKED_CENTERS = np.array([[3.,8.],[7.,8.],[11.,8.],[3.,18.],[7.,18.],[11.,18.], EXTRA_ROBOT])
PARKED_RADIUS = .65
angles = np.arange(8) * np.pi / 4
PARKED_POLYGONS = PARKED_CENTERS[:,None,:] + PARKED_RADIUS * np.stack(
    [np.cos(angles), np.sin(angles)], axis=1)[None,:,:]
PARKED_WALLS = np.concatenate([PARKED_POLYGONS, np.roll(PARKED_POLYGONS,-1,axis=1)],axis=2).reshape(-1,4)
WALLS = np.vstack([BASE_WALLS, PARKED_WALLS])

def ray_cast_batch(poses):
    """
    Tum parcaciklar icin 3B NumPy matris islemleriyle tek seferde isin izleme yapar.
    Parametre:
      poses: (M, 3) boyutunda konum dizisi -> [x, y, theta]
    Donus:
      distances: (M, K) boyutunda beklenen sensor olcumleri (z_hat_t^(k),[m])
    """
    poses = np.atleast_2d(poses)

    # (M, K) boyutunda isin acilari ve birim yon vektorleri
    angles = poses[:, 2:3] + RAY_ANGLES[None, :]
    dx = np.cos(angles)  # (M, K)
    dy = np.sin(angles)  # (M, K)

    px = poses[:, 0:1]   # (M, 1)
    py = poses[:, 1:2]   # (M, 1)

    x1 = WALLS[:, 0][None, None, :]  # (1, 1, W)
    y1 = WALLS[:, 1][None, None, :]
    x2 = WALLS[:, 2][None, None, :]
    y2 = WALLS[:, 3][None, None, :]

    dx_e = dx[:, :, None]  # (M, K, 1)
    dy_e = dy[:, :, None]
    px_e = px[:, :, None]
    py_e = py[:, :, None]

    denom = (x1 - x2) * dy_e - (y1 - y2) * dx_e
    valid_denom = np.abs(denom) > 1e-6
    safe_denom = np.where(valid_denom, denom, 1.0)

    t = ((x1 - px_e) * dy_e - (y1 - py_e) * dx_e) / safe_denom
    u = -((x1 - x2) * (y1 - py_e) - (y1 - y2) * (x1 - px_e)) / safe_denom

    hit = valid_denom & (t >= 0.0) & (t <= 1.0) & (u > 0.0)
    u_valid = np.where(hit, u, MAX_RANGE)

    distances = np.min(u_valid, axis=2)
    return np.clip(distances, 0.0, MAX_RANGE)

# 2. ÖĞRENCİ TARAFINDAN TAMAMLANAN DÖRT MCL FONKSİYONU
# Hazır ışın izleme kodunda u işareti ters olduğu için indeksler geriye bakar.
# 24 ışın 360 dereceyi kapsadığından bu yalnızca 12 indekslik sıralama farkıdır.
# Gerçek ve tahmini ölçümlerde aynı sıra korunur; çizimde +pi kullanılır.
# Böylece öğretmenin ray_cast_batch fonksiyonu değiştirilmez.

rng_filter = np.random.default_rng(FILTER_SEED)


# Bayes başlangıcı: bel(x_0) tekdüze; her hipotez eşit ağırlıklı (1/N).
def initialize_particles(num_particles):
    """Bilinmeyen başlangıç pozu için rastgele x, y ve theta üretir."""
    particles = rng_filter.uniform([.5,.5,-np.pi], [19.5,19.5,np.pi], (num_particles,3))
    # Park edilmiş robotların içinde başlangıç hipotezi üretme.
    invalid = np.any(np.linalg.norm(particles[:,None,:2]-PARKED_CENTERS[None,:,:],axis=2)<PARKED_RADIUS,axis=1)
    while invalid.any():
        particles[invalid] = rng_filter.uniform([.5,.5,-np.pi], [19.5,19.5,np.pi], (invalid.sum(),3))
        invalid = np.any(np.linalg.norm(particles[:,None,:2]-PARKED_CENTERS[None,:,:],axis=2)<PARKED_RADIUS,axis=1)
    return particles


# Bayes Prediction: önceki inanç, hareket modeli p(x_t | u_t, x_(t-1)) ile ileri taşınır.
def motion_model(particles, u, motion_noise):
    """Odometriye Gauss gürültüsü ekler, yönü ve x/y konumunu günceller."""
    n = len(particles)
    v, omega = u
    sigma_v, sigma_omega = motion_noise
    particles = particles.copy()
    # Açıyı [-pi, pi) aralığında tut; sonra kendi yönünde ilerle.
    particles[:,2] = (particles[:,2]+omega+rng_filter.normal(0,sigma_omega,n)+np.pi)%(2*np.pi)-np.pi
    v_noisy = v+rng_filter.normal(0,sigma_v,n)
    particles[:,:2] += v_noisy[:,None]*np.stack([np.cos(particles[:,2]),np.sin(particles[:,2])],axis=1)
    particles[:,:2] = np.clip(particles[:,:2], .01, MAP_SIZE-.01)
    return particles


# Bayes Correction: bel(x_t) ∝ p(z_t | x_t, harita) * önsel inanç.
def sensor_model(particles, z_real, sensor_sigma):
    """24 ışının ölçüm farkından normalize edilmiş hipotez ağırlığı hesaplar."""
    if sensor_sigma <= 0:
        raise ValueError('Sensor sigma pozitif olmalı.')
    z_pred = ray_cast_batch(particles)
    log_weights = -.5*np.sum(((z_pred-z_real)/sensor_sigma)**2,axis=1)
    # Log-Sum-Exp: en büyük log-ağırlığı çıkar; en az bir exp değeri 1 olur.
    weights = np.exp(log_weights-log_weights.max())
    return weights/weights.sum()


# Bayes sonsal dağılımının örneklenmesi: yüksek ağırlıklılar daha sık seçilir.
def resample(particles, weights):
    """Sistematik yeniden örnekleme; eşit aralıklı seçim ve %2 rastgele enjeksiyon."""
    n = len(particles)
    cumulative = np.cumsum(weights)
    cumulative[-1] = 1.0
    positions = (rng_filter.random()+np.arange(n))/n
    selected = particles[np.searchsorted(cumulative,positions)].copy()
    n_random = max(1,int(n*INJECTION_RATE))
    selected[-n_random:] = initialize_particles(n_random)
    return selected


# 3. SİMÜLASYON - gerçek poz filtreye verilmez, yalnızca ölçüm ve kontrol verilir.
# Alt koridor -> sağdaki açıklık -> kuzey -> merkez test alanı.
COMMANDS = ([(.45,0.)]*34 + [(0.,np.pi/2/10)]*10 + [(.45,0.)]*22
            + [(0.,np.pi/2/10)]*10 + [(.45,0.)]*25)


# Sonsal parçacıkların konum ortalaması ve dairesel yönelim ortalaması.
def estimate_pose(particles):
    xy = np.mean(particles[:,:2], axis=0)
    theta = np.arctan2(np.mean(np.sin(particles[:,2])),np.mean(np.cos(particles[:,2])))
    return np.array([*xy,theta])


class Simulation:
    def __init__(self, n=NUM_PARTICLES, sigma=SENSOR_SIGMA):
        global rng_filter
        rng_filter = np.random.default_rng(FILTER_SEED)
        self.rng_world = np.random.default_rng(WORLD_SEED)
        self.n, self.sigma = int(n),float(sigma)
        self.robot_pose = np.array([3.,4.,0.])
        self.particles = initialize_particles(self.n)
        self.step = 0
        self.z = None
        self.true_path, self.est_path, self.errors, self.heading_errors = [],[],[],[]
        self.record()

    # Gerçek poz yalnızca telemetri ve hata ölçümünde kullanılır.
    def record(self):
        self.estimate = estimate_pose(self.particles)
        self.true_path.append(self.robot_pose[:2].copy())
        self.est_path.append(self.estimate[:2].copy())
        self.errors.append(float(np.linalg.norm(self.robot_pose[:2]-self.estimate[:2])))
        delta = self.robot_pose[2]-self.estimate[2]
        self.heading_errors.append(float(abs(np.degrees(np.arctan2(np.sin(delta),np.cos(delta))))))

    # Simülasyon adımı: gerçek hareket/ölçüm -> prediction -> correction -> resampling.
    def advance(self):
        if self.step >= len(COMMANDS):
            return False
        v, omega = COMMANDS[self.step]
        # Gerçek robotun fiziksel kayması, filtrenin kendi gürültüsünden ayrı.
        self.robot_pose[2] += omega+self.rng_world.normal(0,.01)
        self.robot_pose[:2] += (v+self.rng_world.normal(0,.02,2))*np.array([np.cos(self.robot_pose[2]),np.sin(self.robot_pose[2])])
        self.z = np.clip(ray_cast_batch(self.robot_pose)[0]+self.rng_world.normal(0,.12,NUM_RAYS),0,MAX_RANGE)
        self.particles = motion_model(self.particles,[v,omega],MOTION_NOISE)
        weights = sensor_model(self.particles,self.z,self.sigma)
        self.particles = resample(self.particles,weights)
        self.step += 1
        self.record()
        return True


# 4. MATPLOTLIB - INDUSTRIAL ENGINEERING SIMULATOR
BG='#e8ebee'; INK='#26323e'; MUTED='#657481'; BORDER='#c4cbd1'
YELLOW='#e9a51a'; BLUE='#2563eb'; RED='#c73532'; GREEN='#16834a'; FLOOR='#f1f3f4'


class Dashboard:
    def __init__(self):
        self.sim = Simulation()
        self.running = False
        self.show_lidar = True
        self.fig = plt.figure(figsize=(15.4,8.8),facecolor=BG)
        self.fig.canvas.manager.set_window_title('Robot Test Merkezi | MCL')
        # Harita geniş; tüm kontroller ayrı sağ kolonda.
        self.fig.add_artist(Rectangle((0,.907),1,.093,transform=self.fig.transFigure,facecolor=INK,edgecolor='none'))
        self.fig.add_artist(Rectangle((0,.907),.008,.093,transform=self.fig.transFigure,facecolor=YELLOW,edgecolor='none'))
        self.fig.text(.035,.959,'OTONOM ROBOT TEST MERKEZİ',color='white',fontsize=21,weight='bold',va='center')
        self.fig.text(.035,.925,'MONTE CARLO LOKALİZASYONU   /   2B LiDAR   /   20 × 20 m',color='#d7dfe6',fontsize=10,va='center')
        self.status = self.fig.text(.966,.95,'HAZIR',ha='right',va='center',color='#f8cc60',weight='bold',fontsize=13)
        self.ax = self.fig.add_axes([.055,.13,.565,.745],facecolor=FLOOR)
        self.draw_map()
        self.make_telemetry()
        self.make_controls()
        # Sabit tempo; yalnızca değişen çizimleri yenile (blit destekleniyorsa).
        self.use_blit = self.fig.canvas.supports_blit
        self.background = None
        self.dynamic_artists = [self.lidar, self.scatter, self.arrows, self.real_line,
                                self.est_line, self.est_marker, self.est_arrow,
                                *self.robot_parts, self.error_line, *self.tiles, *self.corridor_labels]
        if self.use_blit:
            for artist in self.dynamic_artists:
                artist.set_animated(True)
            self.fig.canvas.mpl_connect('draw_event', self.cache_background)
        self.timer = self.fig.canvas.new_timer(interval=95)
        self.timer.add_callback(self.tick)
        self.fig.canvas.mpl_connect('close_event',lambda event:self.timer.stop())
        self.update()

    def draw_map(self):
        ax = self.ax
        ax.set_xlim(-.25,20.25); ax.set_ylim(-.25,20.25);ax.set_aspect('equal')
        ax.set_xticks(np.arange(0,21,2));ax.set_yticks(np.arange(0,21,2))
        ax.grid(True,color='#cbd2d8',linewidth=.65,alpha=.6)
        ax.set_axisbelow(True);ax.tick_params(colors=MUTED,labelsize=9)
        ax.set_xlabel('X (metre)',color=INK);ax.set_ylabel('Y (metre)',color=INK)
        for spine in ax.spines.values():spine.set_color(BORDER)
        # Zemin işaretleri dekoratiftir; gerçek engeller WALLS dizisinden çizilir.
        for y in [2,12]:
            ax.add_patch(Rectangle((0,y),16,4,facecolor='#dfe5e9',edgecolor='none',alpha=.65,zorder=0))
        self.corridor_labels = []
        for y,txt in [(2.5,'TEST KORİDORU A'),(12.5,'TEST KORİDORU B')]:
            self.corridor_labels.append(ax.text(7,y,txt,ha='center',va='center',color=MUTED,fontsize=9,weight='bold',zorder=15))
        for cx,cy in np.vstack([PARKED_CENTERS, EMPTY_PARK]):
            ax.add_patch(Rectangle((cx-.8,cy-.8),1.6,1.6,fill=False,edgecolor='#c18c21',linewidth=1,linestyle='--'))
            if not np.allclose([cx,cy], EXTRA_ROBOT) and not np.allclose([cx,cy], EMPTY_PARK):
                ax.text(cx,cy-1.02,'PARK',ha='center',va='center',fontsize=6.8,color=MUTED)
        for center,poly in zip(PARKED_CENTERS,PARKED_POLYGONS):
            x,y=center
            ax.add_patch(Polygon(poly,closed=True,facecolor=YELLOW if np.allclose(center,EXTRA_ROBOT) else '#aeb9c3',edgecolor=INK,linewidth=1.5,zorder=3))
            ax.add_patch(Circle((x,y),.45,facecolor='#edf0f3',edgecolor='#64748b',linewidth=.9,zorder=4))
            ax.add_patch(Circle((x,y),.22,facecolor=INK,edgecolor='none',zorder=5))
            ax.add_patch(Circle((x,y),.09,facecolor='#37a8e4',edgecolor='none',zorder=6))
        ax.add_collection(LineCollection(BASE_WALLS.reshape(-1,2,2),colors=INK,linewidths=3,zorder=4))
        ax.annotate('EK ROBOT',xy=EXTRA_ROBOT,xytext=(16.8,9.1),ha='center',fontsize=8,
                    color='#80530c',weight='bold',arrowprops=dict(arrowstyle='-',color='#80530c',lw=.8))
        ax.text(EMPTY_PARK[0],EMPTY_PARK[1]+1.1,'BOŞ PARK',ha='center',fontsize=8,color=MUTED,weight='bold')
        ax.text(7,10,'MERKEZ TEST ALANI',ha='center',va='center',fontsize=10,color='#a0aab3',weight='bold')
        self.lidar = LineCollection([],colors=RED,linewidths=.75,alpha=.26,zorder=1)
        ax.add_collection(self.lidar)
        self.scatter=ax.scatter([],[],s=10,c=BLUE,alpha=.52,edgecolors='none',label='Parçacıklar',zorder=14)
        self.arrows = LineCollection([],colors=BLUE,linewidths=.55,alpha=.46,zorder=5)
        ax.add_collection(self.arrows)
        self.real_line,=ax.plot([],[],'--',color=RED,lw=1.9,label='Gerçek rota',zorder=6)
        self.est_line,=ax.plot([],[],color=GREEN,lw=1.7,label='MCL tahmin rotası',zorder=6)
        self.est_marker,=ax.plot([],[],'o',mfc=GREEN,mec='white',mew=1,ms=8,label='MCL tahmini',zorder=9)
        self.est_arrow,=ax.plot([],[],color=GREEN,lw=2,zorder=9)
        # Hareketli dört tekerlekli robot, yerel koordinatlarda çizilip döndürülür.
        self.robot_parts=[]
        for x in [-.34,.13]:
            for y in [-.32,.21]:
                self.robot_parts.append(Rectangle((x,y),.21,.11,facecolor=INK,edgecolor='none',zorder=10))
        self.robot_parts += [FancyBboxPatch((-.42,-.24),.84,.48,boxstyle='round,pad=0.015,rounding_size=.09',facecolor=YELLOW,edgecolor=INK,linewidth=1.2,zorder=11),
                             Rectangle((-.31,-.15),.22,.3,facecolor='#475569',edgecolor='none',zorder=12),
                             Circle((.12,0),.135,facecolor=INK,edgecolor='white',linewidth=.6,zorder=12),
                             Circle((.12,0),.065,facecolor='#38bdf8',edgecolor='none',zorder=13),
                             Polygon([[.43,0],[.31,.12],[.31,-.12]],closed=True,facecolor=RED,edgecolor='none',zorder=13)]
        for part in self.robot_parts: ax.add_patch(part)
        # Gerçek robot lejantı için boş veri işaretçisi.
        ax.plot([],[],'s',mfc=YELLOW,mec=INK,ms=8,ls='none',label='Gerçek robot')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.105),ncol=5,fontsize=8,frameon=False,columnspacing=1.0,handlelength=1.5)

    def panel(self,x,y,w,h):
        ax=self.fig.add_axes([x,y,w,h],facecolor='white')
        ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():spine.set_color(BORDER)
        return ax

    def make_telemetry(self):
        self.fig.text(.66,.865,'01  /  TELEMETRİ',color=INK,fontsize=12,weight='bold')
        self.tiles=[]
        for x,y,label in [(.66,.748,'KONUM HATASI'),(.822,.748,'YÖNELİM HATASI'),(.66,.643,'PARÇACIK SAYISI'),(.822,.643,'SİMÜLASYON ADIMI')]:
            ax=self.panel(x,y,.145,.086)
            ax.text(.07,.77,label,transform=ax.transAxes,color=MUTED,fontsize=8.5,weight='bold')
            self.tiles.append(ax.text(.07,.21,'—',transform=ax.transAxes,color=INK,fontsize=21,weight='bold'))
        self.graph=self.fig.add_axes([.69,.433,.267,.163],facecolor='white')
        self.graph.set_title('Konum hatası / adım',loc='left',fontsize=10,color=INK,weight='bold')
        self.graph.set_xlim(0,len(COMMANDS));self.graph.set_ylim(0,12)
        self.graph.set_ylabel('metre',fontsize=8,color=MUTED);self.graph.tick_params(labelsize=8,colors=MUTED)
        self.graph.grid(True,color='#d8dfe4',linewidth=.6)
        for s in self.graph.spines.values():s.set_color(BORDER)
        self.error_line,=self.graph.plot([],[],color=BLUE,lw=1.7)

    def make_controls(self):
        self.fig.text(.66,.384,'02  /  SİMÜLASYON KONTROLÜ',color=INK,fontsize=12,weight='bold')
        self.fig.text(.66,.348,'Parçacık sayısı',color=INK,fontsize=10)
        self.n_slider=Slider(self.fig.add_axes([.66,.315,.27,.022]),'',100,2000,valinit=NUM_PARTICLES,valstep=100,color=YELLOW)
        self.fig.text(.66,.282,'Sensor sigma (m)',color=INK,fontsize=10)
        self.s_slider=Slider(self.fig.add_axes([.66,.249,.27,.022]),'',.1,3.,valinit=SENSOR_SIGMA,valstep=.1,color=YELLOW,valfmt='%.1f')
        self.check=CheckButtons(self.fig.add_axes([.66,.189,.25,.044],facecolor=BG),['LiDAR ışınlarını göster'],[True])
        for sp in self.check.ax.spines.values():sp.set_visible(False)
        for label in self.check.labels:label.set_fontsize(10);label.set_color(INK)
        self.check.on_clicked(self.toggle_lidar)
        self.buttons=[]
        for x,label,callback,color in [(.66,'BAŞLAT',self.start,'#e9a51a'),(.765,'DURAKLAT',self.pause,'#d5dce1'),(.87,'YENİDEN',self.reset,'#d5dce1')]:
            b=Button(self.fig.add_axes([x,.119,.095,.05]),label,color=color,hovercolor='#f4ca70')
            b.label.set_fontsize(9);b.label.set_weight('bold');b.label.set_color(INK)
            b.on_clicked(callback);self.buttons.append(b)
        self.fig.text(.66,.082,'Parametre değişikliği yeni deneyi hazırlar.',fontsize=9,color=MUTED)
        self.fig.text(.66,.058,'Aynı gerçek rota • 24 ışın • %2 rastgele enjeksiyon',fontsize=8.5,color=MUTED)
        self.fig.text(.66,.035,'Mavi noktalar: konum hipotezleri.',fontsize=8.5,color=MUTED)
        self.n_slider.on_changed(self.reset);self.s_slider.on_changed(self.reset)

    def toggle_lidar(self,label):
        self.show_lidar=bool(self.check.get_status()[0]);self.update()

    def start(self,event=None):
        if self.sim.step>=len(COMMANDS):self.reset()
        self.running=True;self.status.set_text('ÇALIŞIYOR');self.timer.start();self.fig.canvas.draw_idle()

    def pause(self,event=None):
        self.running=False;self.timer.stop();self.status.set_text('DURAKLATILDI');self.fig.canvas.draw_idle()

    def reset(self,event=None):
        self.running=False;self.timer.stop()
        self.sim=Simulation(int(self.n_slider.val),float(self.s_slider.val))
        self.status.set_text('HAZIR');self.background=None;self.update()

    def tick(self):
        if self.running:
            self.sim.advance();self.update()
            if self.sim.step>=len(COMMANDS):
                self.running=False;self.timer.stop();self.status.set_text('TAMAMLANDI');self.fig.canvas.draw_idle()
        return True

    def update(self):
        s=self.sim;p=s.particles;robot=s.robot_pose;est=s.estimate
        # Üst üste gelen kopyaları yapay konum kaydırmadan, daha büyük noktayla göster.
        unique_xy, counts = np.unique(p[:,:2], axis=0, return_counts=True)
        self.scatter.set_offsets(unique_xy)
        self.scatter.set_sizes(9+np.minimum(95,5*np.sqrt(counts-1)))
        # Sayılar yalnız koridor geometrisine göre hesaplanır, gerçek poz kullanılmaz.
        for label, low, name in zip(self.corridor_labels, [2,12], ['A','B']):
            count = np.count_nonzero((p[:,0]<=16) & (p[:,1]>=low) & (p[:,1]<=low+4))
            label.set_text(f'TEST KORİDORU {name}  /  {count} parçacık')
        q=p[::max(1,len(p)//120)]
        ends=q[:,:2]+.25*np.stack([np.cos(q[:,2]),np.sin(q[:,2])],axis=1)
        self.arrows.set_segments(np.stack([q[:,:2],ends],axis=1))
        real=np.asarray(s.true_path);pred=np.asarray(s.est_path)
        self.real_line.set_data(real[:,0],real[:,1]);self.est_line.set_data(pred[:,0],pred[:,1])
        self.est_marker.set_data([est[0]],[est[1]])
        self.est_arrow.set_data([est[0],est[0]+.55*np.cos(est[2])],[est[1],est[1]+.55*np.sin(est[2])])
        transform=Affine2D().rotate(robot[2]).translate(*robot[:2])+self.ax.transData
        for part in self.robot_parts:part.set_transform(transform)
        if self.show_lidar and s.z is not None:
            a=robot[2]+RAY_ANGLES+np.pi  # hazır kodun ters sırasına uygun gerçek yön
            end=robot[:2]+s.z[:,None]*np.stack([np.cos(a),np.sin(a)],axis=1)
            self.lidar.set_segments(np.stack([np.broadcast_to(robot[:2],end.shape),end],axis=1))
        else:self.lidar.set_segments([])
        for tile,value in zip(self.tiles,[f'{s.errors[-1]:.2f} m',f'{s.heading_errors[-1]:.1f}°',str(s.n),f'{s.step} / {len(COMMANDS)}']):tile.set_text(value)
        self.error_line.set_data(np.arange(len(s.errors)),s.errors)
        # Sabit eksen aralığı sayesinde her adımda eksen/etiket çizimi gerekmez.
        max_error = max(s.errors)
        if max_error > self.graph.get_ylim()[1]:
            self.graph.set_ylim(0,max_error*1.15)
            self.background = None
        self.refresh_canvas()

    def cache_background(self, event):
        """Pencere çizildiğinde sabit harita ve panel görüntüsünü saklar."""
        self.background = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        self.draw_dynamic()

    def draw_dynamic(self):
        for artist in sorted(self.dynamic_artists, key=lambda a: a.get_zorder()):
            self.fig.draw_artist(artist)

    def refresh_canvas(self):
        """Yalnız hareketli öğeleri çiz; uyumsuz arka uçlarda normal çizime dön."""
        canvas = self.fig.canvas
        if self.use_blit and self.background is not None:
            canvas.restore_region(self.background)
            self.draw_dynamic()
            canvas.blit(self.fig.bbox)
        else:
            canvas.draw_idle()


def run_simulation():
    dashboard=Dashboard()  # Widget ve timer referansları pencere kapanana kadar tutulur.
    plt.show()


if __name__ == '__main__':
    run_simulation()

"""Separate effective alloy records; no production material row is modified."""
from dataclasses import replace
import numpy as np
from ..ast2018.sloping_floor import SlopingFloorSurface

KB=8.617333262145e-5
NAMES=('opening_G0_over_kT','opening_floor_over_kT','log10_opening_scale_GPa',
       'emission_G_over_kT','log10_emission_scale_GPa',
       'Peierls_G_over_kT','log10_Peierls_scale_GPa')
# Exploratory effective-model bounds, not measured alloy constants.
BOUNDS=((15.,180.),(2.,38.),(-1.,2.8),(5.,100.),(-2.,2.5),(2.,100.),(-2.,2.5))
SLOPING_NAMES=('opening_floor_over_kT','opening_amplitude_over_kT',
               'log10_opening_scale_GPa','opening_tail_exponent',
               'emission_G0_over_kT','log10_emission_scale_GPa',
               'Peierls_G_over_kT','log10_Peierls_scale_GPa')
# Search bounds only; the 40 kT emission seed is not a fitted constraint.
SLOPING_BOUNDS=((1.,45.),(1.,180.),(-1.,2.8),(.05,1.5),
                (5.,100.),(-2.,2.5),(2.,100.),(-2.,2.5))


def material(base,T,x,material_id,opening_family='exp_constant_floor'):
    if opening_family=='exp_log_tail_scaled':
        # The previously used fatigue law has a genuinely continuing
        # high-stress slope. Its implementation owns the strict G*>0 domain.
        from ..literature_ct_log_tail.materials_scaled import material as log_tail_material
        return log_tail_material(base,T,x,material_id)
    if opening_family=='sloping_tail':
        return sloping_material(base,T,x,material_id)
    if opening_family!='exp_constant_floor':
        raise ValueError(f'Unknown opening family: {opening_family}')
    x=np.asarray(x,float)
    if x[1]>=x[0]:raise ValueError('floor must be below opening G0')
    physical=(x[0]*KB*T,x[1]*KB*T,10**x[2],x[3]*KB*T,10**x[4],
              x[5]*KB*T,10**x[6])
    g0,gf,so,ge,se,gp,sp=physical
    # Construct the pinned native EXP-floor type directly. The Ast workflow
    # also accepts an independent-floor wrapper; its constructor is different.
    opening=replace(base.cleavage,G00_eV=g0,gT_eV_per_K=0.,
                    sigc0_Pa=so*1e9,sT_Pa_per_K=0.,floor_fraction=gf/g0,Tref_K=T)
    emission=replace(base.emission,G00_eV=ge,gT_eV_per_K=0.,
                     sigc0_Pa=se*1e9,sT_Pa_per_K=0.,Tref_K=T)
    glide=replace(base.peierls,H0_eV=gp,activation_entropy_kB=0.,stress_scale=sp/se)
    release=replace(base.taylor,H0_eV=gp,activation_entropy_kB=0.,stress_scale=sp/se)
    p=replace(base,cleavage=opening,emission=emission,peierls=glide,taylor=release)
    # Native dimensionless blunting law retained; source areal density and
    # carrier normalization are conditional new-alloy inputs, not fit scalars.
    return replace(p,candidate_id=f'CT_{material_id}_{T:g}',rho_source0_m2=1e12,
                   c_blunt=1.)


def sloping_material(base,T,x,material_id):
    """Same native state and Arrhenius rates; replace only the opening surface."""
    x=np.asarray(x,float)
    if x.shape!=(len(SLOPING_NAMES),) or not np.all(np.isfinite(x)):
        raise ValueError('Sloping-tail material requires eight finite coordinates')
    bounds=np.asarray(SLOPING_BOUNDS)
    if np.any(x<bounds[:,0]) or np.any(x>bounds[:,1]):
        raise ValueError('Sloping-tail coordinate outside declared search bounds')
    floor,amplitude,log_scale,exponent,emit,log_emit,glide,log_glide=x
    opening=SlopingFloorSurface(float(floor*KB*T),float(amplitude*KB*T),
        float(10**log_scale*1e9),float(exponent),Tref_K=float(T))
    opening.validate()
    se=float(10**log_emit);sp=float(10**log_glide)
    emission=replace(base.emission,G00_eV=float(emit*KB*T),gT_eV_per_K=0.,
                     sigc0_Pa=se*1e9,sT_Pa_per_K=0.,Tref_K=T)
    peierls=replace(base.peierls,H0_eV=float(glide*KB*T),
                    activation_entropy_kB=0.,stress_scale=sp/se)
    taylor=replace(base.taylor,H0_eV=float(glide*KB*T),
                   activation_entropy_kB=0.,stress_scale=sp/se)
    p=replace(base,cleavage=opening,emission=emission,peierls=peierls,
              taylor=taylor)
    return replace(p,candidate_id=f'CT_sloping_{material_id}_{T:g}',
                   rho_source0_m2=1e12,c_blunt=1.)


class BarrierlessCleavageError(ValueError):
    """The declared opening barrier reached zero at the current tip stress.

    The opening law is only admissible where its barrier is positive and is
    deliberately not clipped. A state whose tip stress has driven it to zero
    is barrierless (unstable) cleavage, a physical end of the test.
    """


# Handbook room-temperature mass densities (kg/m^3), used only for the
# shear-wave-speed bound on dislocation glide, c_s = sqrt(G/rho). Matched by
# material-id prefix; longest prefix wins. Unknown materials fail closed.
MASS_DENSITY_KG_M3=(
    ('CrMnFeCoNi',7900.),('CrCoNi',8300.),('W',19250.),('alpha_Fe',7874.),
    ('Fe',7874.),('CuAl25',8860.),('CuCrZr',8890.),('Cu',8960.),
    ('AA2090',2590.),('CM_Al',2700.),('A516',7850.),('AM60B',1800.),
    ('Beta21S',4940.),('TZM',10220.),('MHC',10220.),('Mo',10220.))


def mass_density_kg_m3(material_id):
    matches=[(len(p),rho) for p,rho in MASS_DENSITY_KG_M3 if str(material_id).startswith(p)]
    if not matches:
        raise ValueError(f'no mass density declared for material {material_id!r}')
    return max(matches)[1]


def shear_wave_speed_m_s(G_Pa,material_id):
    G=float(G_Pa)
    if not (np.isfinite(G) and G>0):
        raise ValueError('shear modulus must be positive and finite')
    return float(np.sqrt(G/mass_density_kg_m3(material_id)))


def physics_record(base,specimen,material_id,bins,*,mpz_length_m=None,
                   source_zone_length_m=None,blunting_length_m=None):
    fcc=material_id.startswith('CrCoNi')
    # Effective isotropic two-channel orientation, explicitly NOT W crystal
    # geometry or a microscopic FCC/BCC slip-system representation.
    grain=25e-6 if fcc else 150e-6
    length=1e-3 if fcc else 600e-6
    domain=length if mpz_length_m is None else float(mpz_length_m)
    source=length/16 if source_zone_length_m is None else float(source_zone_length_m)
    blunt=length/8 if blunting_length_m is None else float(blunting_length_m)
    p=replace(base,G_Pa=specimen.shear_modulus_Pa,nu=specimen.nu,
        b_m=0.255e-9 if fcc else .272e-9,r0_m=1e-9,
        mpz_length_m=domain,n_bins=int(bins),active_strip_width_m=grain,
        source_zone_length_m=source,blunting_length_m=blunt,
        reference_front_width_m=grain,minimum_front_width_m=1e-8,
        maximum_front_width_m=grain,
        reference_source_area_m2=1e-9*grain,
        emission_schmid_factors=(.5,.5),shielding_orientation_factors=(1.,-1.),
        rho_forest_floor_m2=1e12,taylor_phi_max=float('inf'))
    p.validate()
    return p

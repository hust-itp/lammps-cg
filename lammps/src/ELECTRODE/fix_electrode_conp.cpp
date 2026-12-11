/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing authors: Ludwig Ahrens-Iwers (TUHH), Shern Tee (UQ), Robert Meißner (TUHH)
------------------------------------------------------------------------- */

#include "fix_electrode_conp.h"

#include "atom.h"
#include "citeme.h"
#include "comm.h"
#include "domain.h"
#include "electrode_math.h"
#include "electrode_matrix.h"
#include "electrode_vector.h"
#include "error.h"
#include "force.h"
#include "group.h"
#include "input.h"
#include "kspace.h"
#include "math_const.h"
#include "memory.h"
#include "modify.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "pair.h"
#include "text_file_reader.h"
#include "update.h"
#include "variable.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <utility>

using namespace LAMMPS_NS;
using namespace MathConst;

static constexpr double SMALL = 1e-16;

extern "C" {
void dgetrf_(const int *M, const int *N, double *A, const int *lda, int *ipiv, int *info);
void dgetri_(const int *N, double *A, const int *lda, const int *ipiv, double *work,
             const int *lwork, int *info);
}

static const char cite_fix_electrode[] =
    "fix electrode command:\n\n"
    "@article{Ahrens2022\n"
    "author = {Ahrens-Iwers, Ludwig J.V. and Janssen, Mahijs and Tee, Shern R. and Mei{\\ss}ner, "
    "Robert H.},\n"
    "doi = {10.1063/5.0099239},\n"
    "title = {{ELECTRODE: An electrochemistry package for LAMMPS}},\n"
    "journal = {The Journal of Chemical Physics},\n"
    "year = {2022}\n"
    "volume = {157},\n"
    "pages = {084801},\n"
    "}\n";

//     0        1      2              3    4
// fix fxupdate group1 electrode/conp pot1 eta couple group2 pot2
FixElectrodeConp::FixElectrodeConp(LAMMPS *lmp, int narg, char **arg) :
    Fix(lmp, narg, arg), elyt_vector(nullptr), elec_vector(nullptr), capacitance(nullptr),
    elastance(nullptr), pair(nullptr), mat_neighlist(nullptr), vec_neighlist(nullptr),
    recvcounts(nullptr), displs(nullptr), iele_gathered(nullptr), buf_gathered(nullptr),
    potential_i(nullptr), potential_iele(nullptr), bj_size(0), bj_nx(0), bj_ny(0), bj_nz(0),
    bj_nblocks(0), bj_nbuild(0)
{
  if (lmp->citeme) lmp->citeme->add(cite_fix_electrode);
  if (atom->map_style == Atom::MAP_NONE)
    error->all(FLERR, "Fix {} requires an atom map, see atom_modify", style);

  // fix.h output flags
  scalar_flag = 1;
  vector_flag = 1;
  extscalar = 1;
  extvector = 0;
  extarray = 0;

  virial_global_flag = 1;    // use virials of this fix
  thermo_virial = 1;         // set vflags for v_tally

  bool default_algo = true;
  algo = Algo::MATRIX_INV;
  matrix_algo = true;
  cg_threshold = 0.;
  write_inv = write_mat = write_vec = read_inv = read_mat = false;
  symm = false;
  ffield = false;
  thermo_time = 0.;

  top_group = 0;
  intelflag = false;
  tfflag = false;
  etaflag = false;
  timer_flag = false;

  update_time = 0;
  mult_time = 0;
  n_call = n_cg_step = 0;

  defl_use = 0;
  defl_keep = 0;
  extrap_max = 0;
  minres_init = true;
  q_history_count = 0;
  q_history = std::vector<std::vector<double>>(4);
  defl_k = 0;
  defl_use_k = 0;

  gcd_mode = false;
  constraint_current_key = 0;

  qtotal = 0.;
  qtotal_var_style = VarStyle::UNSET;

  // read fix command
  fixname = std::string(arg[0]);
  groups = std::vector<int>(1, igroup);
  group_bits = std::vector<int>(1, groupbit);
  group_psi_var_names = std::vector<std::string>(1);
  group_psi_var_styles = std::vector<VarStyle>(1, VarStyle::CONST);
  group_psi_const = std::vector<double>(1);
  etypes_neighlists = false;
  if (strstr(arg[3], "v_") == arg[3]) {
    std::string vname = arg[3];
    group_psi_var_names[0] = vname.substr(2);
    group_psi_var_styles[0] = VarStyle::EQUAL;
  } else
    group_psi_const[0] = utils::numeric(FLERR, arg[3], false, lmp);
  char *eta_str = arg[4];
  bool etanull = (strcmp(eta_str, "NULL") == 0);
  if (!etanull) eta = utils::numeric(FLERR, eta_str, false, lmp);
  int iarg = 5;
  while (iarg < narg) {
    if ((strcmp(arg[iarg], "couple") == 0)) {
      if (iarg + 3 > narg) error->all(FLERR, "Need two arguments after couple keyword");
      int id = group->find(arg[++iarg]);
      if (id < 0) error->all(FLERR, "Group {} does not exist", arg[iarg]);
      groups.push_back(id);
      group_bits.push_back(group->bitmask[id]);
      ++iarg;
      if (strstr(arg[iarg], "v_") == arg[iarg]) {
        std::string vname = arg[iarg];
        group_psi_var_names.push_back(vname.substr(2));
        group_psi_var_styles.push_back(VarStyle::EQUAL);
        group_psi_const.push_back(0.);
      } else {
        std::string null;
        group_psi_var_names.push_back(null);
        group_psi_var_styles.push_back(VarStyle::CONST);
        group_psi_const.push_back(utils::numeric(FLERR, arg[iarg], false, lmp));
      }
    } else if ((strcmp(arg[iarg], "algo") == 0)) {
      if (!default_algo) error->one(FLERR, "Algorithm can be set only once");
      default_algo = false;
      if (iarg + 2 > narg) error->all(FLERR, "Need at least one argument after algo command");
      char *algo_arg = arg[++iarg];
      bool cg_algo = false;
      if ((strcmp(algo_arg, "mat_inv") == 0)) {
        algo = Algo::MATRIX_INV;
        matrix_algo = true;
      } else if ((strcmp(algo_arg, "mat_cg") == 0)) {
        algo = Algo::MATRIX_CG;
        matrix_algo = true;
        cg_algo = true;
      } else if ((strcmp(algo_arg, "cg") == 0)) {
        algo = Algo::CG;
        matrix_algo = false;
        cg_algo = true;
      } else {
        error->all(FLERR, "Unknown algo keyword {}", algo_arg);
      }
      if (cg_algo) {
        if (iarg + 2 > narg) error->all(FLERR, "Need one argument after algo cg command");
        cg_threshold = utils::numeric(FLERR, arg[++iarg], false, lmp);
      }
    } else if ((strncmp(arg[iarg], "write", 5) == 0)) {
      if (iarg + 2 > narg) error->all(FLERR, "Need one argument after write command");
      if ((strcmp(arg[iarg], "write_inv") == 0)) {    // capacitance matrix
        write_inv = true;
        output_file_inv = arg[++iarg];
      } else if ((strcmp(arg[iarg], "write_mat") == 0)) {    // elastance matrix
        write_mat = true;
        output_file_mat = arg[++iarg];
      } else if ((strcmp(arg[iarg], "write_vec") == 0)) {    // b vector
        write_vec = true;
        output_file_vec = arg[++iarg];
      } else {
        error->all(FLERR, "Illegal fix {} command with write", style);
      }
    } else if ((strncmp(arg[iarg], "read", 4) == 0)) {
      if (iarg + 2 > narg) error->all(FLERR, "Need one argument after read command");
      if ((strcmp(arg[iarg], "read_inv") == 0)) {
        read_inv = true;
        input_file_inv = arg[++iarg];
      } else if ((strcmp(arg[iarg], "read_mat") == 0)) {
        read_mat = true;
        input_file_mat = arg[++iarg];
      } else {
        error->all(FLERR, "Illegal fix {} command with read", style);
      }
    } else if ((strcmp(arg[iarg], "temp") == 0)) {
      if (iarg + 4 > narg) error->all(FLERR, "Need three arguments after temp command");
      if (!utils::strmatch(style, "electrode/thermo"))
        error->all(FLERR, "temp keyword not available for fix {}", style);
      thermo_temp = force->boltz / force->qe2f * utils::numeric(FLERR, arg[++iarg], false, lmp);
      thermo_time = utils::numeric(FLERR, arg[++iarg], false, lmp);
      thermo_init = utils::inumeric(FLERR, arg[++iarg], false, lmp);
    } else if ((strcmp(arg[iarg], "qtotal") == 0)) {
      if (iarg + 2 > narg) error->all(FLERR, "Need one argument after qtotal keyword");
      if (strcmp(this->style, "electrode/conq") == 0)
        error->all(FLERR, "qtotal keyword not available for electrode/conq");
      ++iarg;
      if (strstr(arg[iarg], "v_") == arg[iarg]) {
        std::string vname = arg[iarg];
        qtotal_var_name = vname.substr(2);
        qtotal_var_style = VarStyle::EQUAL;
      } else {
        qtotal = utils::numeric(FLERR, arg[iarg], false, lmp);
        qtotal_var_style = VarStyle::CONST;
      }
    } else if ((strcmp(arg[iarg], "eta") == 0)) {
      if (iarg + 2 > narg) error->all(FLERR, "Need one argument after eta command");
      etaflag = true;
      int is_double, cols, ghost;
      eta_index = atom->find_custom_ghost(arg[++iarg] + 2, is_double, cols, ghost);
      if (eta_index == -1)
        error->all(FLERR, "eta keyword requires name of previously defined property");
      if (!is_double) error->all(FLERR, "eta keyword requires double-valued property/atom vector");
      if (cols != 0) error->all(FLERR, "eta keyword requires property/atom vector not an array");
      if (!ghost) error->all(FLERR, "eta keyword requires property/atom fix with ghost on");
    }
    // toggle parameters
    else if ((strcmp(arg[iarg], "etypes") == 0)) {
      etypes_neighlists = utils::logical(FLERR, arg[++iarg], false, lmp);
    } else if ((strncmp(arg[iarg], "symm", 4) == 0)) {
      symm = utils::logical(FLERR, arg[++iarg], false, lmp);
    } else if ((strcmp(arg[iarg], "ffield") == 0)) {
      ffield = utils::logical(FLERR, arg[++iarg], false, lmp);
    } else if ((strcmp(arg[iarg], "defl_use") == 0)) {
      if (iarg + 2 > narg) error->all(FLERR, "Need one argument after defl_use keyword");
      defl_use = utils::inumeric(FLERR, arg[++iarg], false, lmp);
      if (defl_use < 0) error->all(FLERR, "defl_use must be non-negative");
    } else if ((strcmp(arg[iarg], "defl_keep") == 0)) {
      if (iarg + 2 > narg) error->all(FLERR, "Need one argument after defl_keep keyword");
      defl_keep = utils::inumeric(FLERR, arg[++iarg], false, lmp);
      if (defl_keep < 0) error->all(FLERR, "defl_keep must be non-negative");
    } else if ((strcmp(arg[iarg], "extrap_max") == 0)) {
      if (iarg + 2 > narg) error->all(FLERR, "Need one argument after extrap_max keyword");
      extrap_max = utils::inumeric(FLERR, arg[++iarg], false, lmp);
      if (extrap_max < 0 || extrap_max > 4) error->all(FLERR, "extrap_max must be between 0 and 4");
    } else if ((strcmp(arg[iarg], "minres") == 0)) {
      if (iarg + 2 > narg) error->all(FLERR, "Need one argument after minres keyword");
      minres_init = utils::logical(FLERR, arg[++iarg], false, lmp);
    } else if ((strcmp(arg[iarg], "constraint_file") == 0)) {
      if (iarg + 2 > narg) error->all(FLERR, "Need one argument after constraint_file keyword");
      constraint_input_file = arg[++iarg];
    } else if ((strcmp(arg[iarg], "bjacobi") == 0) || (strcmp(arg[iarg], "block_jacobi") == 0)) {
      if (iarg + 2 > narg) error->all(FLERR, "Need one argument after bjacobi keyword");
      bj_size = utils::inumeric(FLERR, arg[++iarg], false, lmp);
      if (bj_size < 0) error->all(FLERR, "bjacobi block size must be non-negative");
    } else if ((strcmp(arg[iarg], "bjacobi_grid") == 0)) {
      if (iarg + 4 > narg) error->all(FLERR, "Need three arguments after bjacobi_grid keyword");
      bj_nx = utils::inumeric(FLERR, arg[++iarg], false, lmp);
      bj_ny = utils::inumeric(FLERR, arg[++iarg], false, lmp);
      bj_nz = utils::inumeric(FLERR, arg[++iarg], false, lmp);
      if (bj_nx < 0 || bj_ny < 0 || bj_nz < 0)
        error->all(FLERR, "bjacobi_grid arguments must be non-negative");
    } else {
      error->all(FLERR, "Unknown keyword {} for fix {} command", arg[iarg], style);
    }
    iarg++;
  }

  if (qtotal_var_style != VarStyle::UNSET) {
    if (symm) error->all(FLERR, "{} cannot use qtotal keyword with symm on", this->style);
  }
  if (etanull && !etaflag) error->all(FLERR, "If eta is NULL the eta keyword must be used");
  if (defl_keep < defl_use) error->all(FLERR, "defl_keep must be >= defl_use");
  if ((defl_keep > 0 || extrap_max > 0) && algo != Algo::CG)
    error->all(FLERR, "deflation and extrapolation require algo cg");
  if (bj_size > 0) {
    if (bj_size < 2 || bj_size > 64)
      error->all(FLERR, "bjacobi block size must be between 2 and 64");
    if (algo == Algo::MATRIX_INV) error->all(FLERR, "bjacobi requires algo cg or mat_cg");
    if (comm->nprocs != 1)
      error->all(FLERR, "bjacobi is currently implemented for serial runs only (1 MPI process)");
  }

  if (!constraint_input_file.empty()) read_constraint_file();

  // computatonal potential
  group_psi = std::vector<double>(groups.size());
  // union of all coupled groups
  std::string union_group = "conp_group";
  std::string group_cmd = union_group + " union";
  for (int g : groups) {
    group_cmd += " ";
    group_cmd += group->names[g];
  }
  group->assign(group_cmd);
  igroup = group->find(union_group);
  if (igroup < 0) error->all(FLERR, "Failed to create union of groups");
  // construct computes
  need_array_compute = !(read_inv || read_mat) && matrix_algo;
  need_elec_vector = algo == Algo::CG;
  elyt_vector = new ElectrodeVector(lmp, igroup, igroup, eta, true);
  if (need_elec_vector) elec_vector = new ElectrodeVector(lmp, igroup, igroup, eta, false);
  assert(groups.size() == group_bits.size());
  assert(groups.size() == group_psi.size());
  assert(groups.size() == group_psi_const.size());
  assert(groups.size() == group_psi_var_styles.size());
  assert(groups.size() == group_psi_var_names.size());
  assert(igroup == elyt_vector->igroup);
  if (need_elec_vector) assert(igroup == elec_vector->igroup);
  if (algo != Algo::MATRIX_INV) {
    if (read_inv || write_inv)
      error->all(
          FLERR,
          "Selected algorithm does not use inverted matrix. Cannot read/write inverted matrix.");
  }
  if (!matrix_algo && (read_mat || write_mat || write_vec)) {
    error->all(FLERR,
               "Selected algorithm does not use matrix. Cannot read/write matrix or vector.");
  }
  if (read_inv && read_mat) error->all(FLERR, "Cannot read matrix from two files");
  if (write_mat && read_inv)
    error->all(FLERR, "Cannot write elastance matrix if reading capacitance matrix from file");
  num_of_groups = static_cast<int>(groups.size());
  size_vector = num_of_groups;
  array_flag = !!(algo == Algo::MATRIX_INV);
  if (array_flag) {
    size_array_rows = num_of_groups;
    size_array_cols = 2 + 2 * num_of_groups;
  }

  // check groups are consistent
  int *mask = atom->mask;
  int groups_overlap = 0;
  for (int i = 0; i < atom->nlocal; i++) {
    int m = mask[i];
    int matches = 0;
    for (int bit : group_bits)
      if (m & bit) matches++;
    if (matches > 1) {
      groups_overlap++;
    } else {
      assert(!matches == !(m & group->bitmask[igroup]));
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &groups_overlap, 1, MPI_INT, MPI_SUM, world);
  if (groups_overlap) error->all(FLERR, "Groups may not overlap");
  groupbit = group->bitmask[igroup];
  ngroup = group->count(igroup);

  if (matrix_algo) {
    memory->create(iele_gathered, ngroup, "FixElectrode:iele_gathered");
    memory->create(buf_gathered, ngroup, "FixElectrode:buf_gathered");
    memory->create(potential_iele, ngroup, "FixElectrode:potential_iele");
  }

  atom->add_callback(Atom::GROW);    // atomvec track local electrode atoms
  comm_reverse = 1;
  comm_forward = 1;

  nlocalele = 0;

  nmax = 0;
}

/* ---------------------------------------------------------------------- */

int FixElectrodeConp::modify_param(int narg, char **arg)
{
  if (strcmp(arg[0], "tf") == 0) {
    if (narg < 4) error->all(FLERR, "Incorrect number of arguments for fix_modify {}", style);
    tfflag = true;
    // read atom type, Thomas-Fermi length, and voronoi volume (reciprocal
    // number density)
    int const type = utils::inumeric(FLERR, arg[1], false, lmp);
    double const len = utils::numeric(FLERR, arg[2], false, lmp);
    double const voronoi = utils::numeric(FLERR, arg[3], false, lmp);
    // check type exists and is completely in electrode
    int not_in_ele = 0;
    int in_ele = 0;
    for (int i = 0; i < atom->nlocal; i++) {
      if (atom->type[i] == type) {
        if (atom->mask[i] & groupbit)
          in_ele++;
        else
          not_in_ele++;
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, &in_ele, 1, MPI_INT, MPI_SUM, world);
    if (in_ele == 0) error->all(FLERR, "No atoms of type in electrode");
    MPI_Allreduce(MPI_IN_PLACE, &not_in_ele, 1, MPI_INT, MPI_SUM, world);
    if (not_in_ele && (comm->me == 0))
      error->warning(FLERR,
                     "Not all atoms of type in electrode; Thomas-Fermi parameters will be ignored "
                     "for electrolyte");
    // insert into map, replace if already exists
    auto entry = tf_types.find(type);
    if (entry != end(tf_types)) tf_types.erase(entry);
    tf_types.insert(std::pair<int, double>(type, MY_4PI * len * len / voronoi));
    return 4;

  } else if (strcmp(arg[0], "timer") == 0) {
    if (narg < 2) error->all(FLERR, "Incorrect number of arguments for fix_modify {} timer", style);
    timer_flag = utils::logical(FLERR, arg[1], false, lmp);
    return 2;

  } else
    error->all(FLERR, "Unknown argument {} for fix_modify {}", arg[0], style);
  return 0;
}

/* ---------------------------------------------------------------------- */

int FixElectrodeConp::modify_param(const std::string &param_str)
{
  auto args = utils::split_words(param_str);
  char **newarg = new char *[args.size()];
  int i = 0;
  for (const auto &arg : args) { newarg[i++] = (char *) arg.c_str(); }
  int tmp = modify_param(args.size(), newarg);
  delete[] newarg;
  return tmp;
}

/* ---------------------------------------------------------------------- */

int FixElectrodeConp::groupnum_from_name(char *groupname)
{
  int id = group->find(groupname);
  if (id < 0) error->all(FLERR, "Group {} does not exist", groupname);
  for (int g = 0; g < num_of_groups; g++) {
    if (groups[g] == id) return g;
  }
  error->all(FLERR, "Group {} is not coupled by fix electrode", groupname);
  return -1;    // dummy return value
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::init()
{
  pair = nullptr;    // not sure if needed -- remove if unnecessary
  pair = (Pair *) force->pair_match("coul", 0);
  if (pair == nullptr) {    // couldn't find a pair with name coul -- maybe hybrid
    // return 1st hybrid substyle containing 'coul'
    pair = (Pair *) force->pair_match("coul", 0, 1);
  }
  if (pair == nullptr) error->all(FLERR, "Fix electrode couldn't find a Coulombic pair style");

  // error if more than one fix electrode/*
  if (modify->get_fix_by_style("^electrode").size() > 1)
    error->all(FLERR, "More than one fix electrode");

  // make sure electrode atoms are not integrated if a matrix is used for electrode-electrode interaction
  int const nlocal = atom->nlocal;
  int *mask = atom->mask;
  if (matrix_algo) {
    std::vector<Fix *> integrate_fixes;
    for (auto fix : modify->get_fix_list()) {
      if (fix->time_integrate == 0) continue;
      int electrode_mover = 0;
      int fix_groupbit = fix->groupbit;
      for (int j = 0; j < nlocal; j++)
        if ((mask[j] & fix_groupbit) && (mask[j] & groupbit)) electrode_mover = 1;
      MPI_Allreduce(MPI_IN_PLACE, &electrode_mover, 1, MPI_INT, MPI_SUM, world);
      if (electrode_mover && comm->me == 0) integrate_fixes.push_back(fix);
    }
    if (comm->me == 0)
      for (const auto fix : integrate_fixes)
        error->warning(FLERR,
                       "Electrode atoms are integrated by fix {} {}, but fix electrode is using a "
                       "matrix method. For mobile electrodes use the conjugate gradient algorithm "
                       "without matrix ('algo cg').",
                       fix->id, fix->style);
  }

  // check for package intel
  if (etypes_neighlists)
    request_etypes_neighlists();
  else {
    auto Req = neighbor->add_request(this);
    if (intelflag) Req->enable_intel();
  }
}

/* ----------------------------------------------------------------------
   read constraint file: overrides groups and potentials with file input
   format:
     CONP or GCD
     grp1 grp2 ...    (LAMMPS group names)
     t val1 val2 ...   (time and target potentials per group)
------------------------------------------------------------------------- */

void FixElectrodeConp::read_constraint_file()
{
  FILE *fp = fopen(constraint_input_file.c_str(), "r");
  if (!fp) error->one(FLERR, "Cannot open constraint file {}", constraint_input_file);

  char buf[1024];
  std::vector<std::string> lines;
  while (fgets(buf, sizeof(buf), fp)) {
    std::string s(buf);
    size_t start = s.find_first_not_of(" \t\n\r");
    size_t end = s.find_last_not_of(" \t\n\r");
    if (start == std::string::npos) continue;
    s = s.substr(start, end - start + 1);
    if (s[0] == '#') continue;
    lines.push_back(s);
  }
  fclose(fp);

  if (lines.size() < 3)
    error->one(FLERR, "Constraint file {} must have at least 3 lines (mode, groups, data)",
               constraint_input_file);

  // Line 1: constraint mode
  if (lines[0] == "GCD")
    gcd_mode = true;
  else if (lines[0] == "CONP")
    gcd_mode = false;
  else
    error->one(FLERR, "First line of constraint file {} must be CONP or GCD", constraint_input_file);

  // Line 2: group names
  auto grp_names = utils::split_words(lines[1]);
  int num_grps = (int)grp_names.size();
  if (num_grps < 1)
    error->one(FLERR, "Constraint file {} must specify at least one group", constraint_input_file);

  std::vector<int> new_groups(num_grps);
  for (int g = 0; g < num_grps; g++) {
    int id = group->find(grp_names[g]);
    if (id < 0)
      error->one(FLERR, "Group '{}' from constraint file {} does not exist", grp_names[g],
                 constraint_input_file);
    new_groups[g] = id;
  }

  // Remaining lines: time val1 val2 ...
  int nlines = (int)lines.size() - 2;
  constraint_times.resize(nlines);
  constraint_vals.resize(nlines);
  for (int l = 0; l < nlines; l++) {
    auto tokens = utils::split_words(lines[l + 2]);
    if ((int)tokens.size() != num_grps + 1)
      error->one(FLERR, "Constraint file {} line {}: expected {} values, got {}",
                 constraint_input_file, l + 3, num_grps + 1, (int)tokens.size());
    constraint_times[l] = utils::numeric(FLERR, tokens[0], false, lmp);
    if (l == 0 && constraint_times[0] != 0.0)
      error->one(FLERR, "First time in constraint file {} must be 0.0", constraint_input_file);
    if (l > 0 && constraint_times[l] <= constraint_times[l - 1])
      error->one(FLERR, "Times in constraint file {} must be strictly increasing",
                 constraint_input_file);
    constraint_vals[l].resize(num_grps);
    for (int g = 0; g < num_grps; g++)
      constraint_vals[l][g] = utils::numeric(FLERR, tokens[g + 1], false, lmp);
  }

  // Override groups
  groups = new_groups;
  group_bits.resize(num_grps);
  for (int g = 0; g < num_grps; g++)
    group_bits[g] = group->bitmask[new_groups[g]];
  num_of_groups = num_grps;
  size_vector = num_of_groups;

  // Override psi: use CONST style, values filled by update_psi interpolation
  group_psi.assign(num_of_groups, 0.0);
  group_psi_const.assign(num_of_groups, 0.0);
  group_psi_var_names.assign(num_of_groups, std::string());
  group_psi_var_styles.assign(num_of_groups, VarStyle::CONST);

  // Rebuild union group
  std::string union_group = "conp_group";
  std::string group_cmd = union_group + " union";
  for (int g : groups) {
    group_cmd += " ";
    group_cmd += group->names[g];
  }
  group->assign(group_cmd);
  igroup = group->find(union_group);
  if (igroup < 0) error->one(FLERR, "Failed to create union of groups from constraint file");

  constraint_current_key = 0;
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::init_list(int id, NeighList *ptr)
{
  if (etypes_neighlists) {
    if (id == 1)
      mat_neighlist = ptr;
    else if (id == 2)
      vec_neighlist = ptr;
  } else
    mat_neighlist = vec_neighlist = ptr;
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::post_constructor()
{
  if (!ffield) return;
  // ffield: test conditions and set up efield
  if (num_of_groups != 2) error->all(FLERR, "Number of electrodes must be two with ffield yes");
  if (!symm) error->all(FLERR, "Keyword symm off not allowed with ffield yes");
  if (domain->zperiodic == 0 || domain->boundary[2][0] != 0 || domain->boundary[2][1] != 0)
    error->all(FLERR, "Periodic z boundaries required with ffield yes");

  top_group = get_top_group();
  // assign variable names:
  std::string var_vtop = fixname + "_ffield_vtop";
  std::string var_vbot = fixname + "_ffield_vbot";
  std::string var_efield = fixname + "_ffield_zfield";
  // set variables:
  input->variable->set(fmt::format("{} equal f_{}[{}]", var_vbot, fixname, 1 + 1 - top_group));
  input->variable->set(fmt::format("{} equal f_{}[{}]", var_vtop, fixname, 1 + top_group));
  input->variable->set(fmt::format("{} equal (v_{}-v_{})/lz", var_efield, var_vbot, var_vtop));
  // check for other efields and warn if found
  if ((modify->get_fix_by_style("^efield").size() > 0) && (comm->me == 0))
    error->warning(FLERR, "Other efield fixes found -- please make sure this is intended!");
  // call fix command:
  // fix [varstem]_efield all efield 0.0 0.0 [var_vdiff]/lz
  std::string efield_call = fixname + "_efield all efield 0.0 0.0 v_" + var_efield;
  modify->add_fix(efield_call, 1);
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::setup_post_neighbor()
{
  int const nlocal = atom->nlocal;
  int *mask = atom->mask;
  tagint *tag = atom->tag;

  // if Thomas-Fermi, make sure all electrode atoms have parameters
  if (tfflag) {
    int unset_tf = 0;
    int *type = atom->type;
    for (int i = 0; i < nlocal; i++) {
      if ((groupbit & mask[i]) && (tf_types.count(type[i]) == 0)) unset_tf++;
    }
    MPI_Allreduce(MPI_IN_PLACE, &unset_tf, 1, MPI_INT, MPI_SUM, world);
    if (unset_tf)
      error->all(FLERR, "Thomas-Fermi parameters not set for all types in fix {}", style);
  }

  // get equal-style variable ids:
  group_psi_var_ids = std::vector<int>(num_of_groups, -1);
  for (int g = 0; g < num_of_groups; g++) {
    assert(group_psi_var_styles[g] != VarStyle::UNSET);
    if (group_psi_var_styles[g] == VarStyle::CONST) continue;
    const char *var_name = group_psi_var_names[g].c_str();
    int var_id = input->variable->find(var_name);
    if (var_id < 0) error->all(FLERR, "Variable '{}' for fix {} does not exist", var_name, style);
    if (!input->variable->equalstyle(var_id))
      error->all(FLERR, "Variable '{}' for fix {} is not equal-style", var_name, style);
    group_psi_var_ids[g] = var_id;
  }
  if (qtotal_var_style == VarStyle::EQUAL) {
    const char *var_name = qtotal_var_name.c_str();
    int var_id = input->variable->find(var_name);
    if (var_id < 0) error->all(FLERR, "Variable '{}' for fix electrode does not exist", var_name);
    if (!input->variable->equalstyle(var_id))
      error->all(FLERR, "Variable '{}' for fix electrode is not equal-style", var_name);
    qtotal_var_id = var_id;
  }

  // pair and list setups:

  evscale = force->qe2f / force->qqrd2e;
  elyt_vector->setup(pair, vec_neighlist, timer_flag);
  if (etaflag) elyt_vector->setup_eta(eta_index);
  if (need_elec_vector) {
    elec_vector->setup(pair, mat_neighlist, timer_flag);
    if (etaflag) elec_vector->setup_eta(eta_index);
    if (tfflag) elec_vector->setup_tf(tf_types);
  }

  auto const order_matrix = [](std::vector<tagint> order, double **mat) {
    size_t n = order.size();
    std::vector<std::vector<double>> ordered_mat(n, std::vector<double>(n));
    for (size_t i = 0; i < n; i++) {
      bigint const gi = order[i];
      for (size_t j = 0; j < n; j++) { ordered_mat[gi][order[j]] = mat[i][j]; }
    }
    return ordered_mat;
  };

  if (matrix_algo) {

    sd_vectors = std::vector<std::vector<double>>(num_of_groups, std::vector<double>(ngroup));
    sb_charges = std::vector<double>(num_of_groups);
    iele_to_group = std::vector<int>(ngroup, -1);
    for (int i = 0; i < nlocal; i++) {
      for (int g = 0; g < num_of_groups; g++) {
        if (mask[i] & group_bits[g]) { iele_to_group[tag_to_iele[tag[i]]] = g; }
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, &iele_to_group.front(), ngroup, MPI_INT, MPI_MAX, world);

    memory->destroy(elastance);
    memory->destroy(capacitance);
    memory->create(elastance, ngroup, ngroup, "fix_electrode:matrix");
    if (read_mat)
      read_from_file(input_file_mat, elastance, "elastance");
    else if (!read_inv) {
      if (etypes_neighlists) neighbor->build_one(mat_neighlist);
      auto array_compute = std::unique_ptr<ElectrodeMatrix>(new ElectrodeMatrix(lmp, igroup, eta));
      array_compute->setup(tag_to_iele, pair, mat_neighlist);
      if (etaflag) array_compute->setup_eta(eta_index);
      if (tfflag) array_compute->setup_tf(tf_types);
      array_compute->compute_array(elastance, timer_flag);
    }    // write_mat before proceeding
    if (comm->me == 0 && write_mat) {
      auto f_mat = fopen(output_file_mat.c_str(), "w");
      if (f_mat == nullptr)
        error->one(FLERR, "Cannot open elastance matrix file {}: {}", output_file_mat,
                   utils::getsyserror());
      write_to_file(f_mat, taglist_bygroup, order_matrix(group_idx, elastance));
      fclose(f_mat);
    }
    if (algo == Algo::MATRIX_INV) {
      capacitance = elastance;
      elastance = nullptr;
      if (read_inv)
        read_from_file(input_file_inv, capacitance, "capacitance");
      else
        invert();
      if (symm) symmetrize();

      // build sd vectors and macro matrices
      MPI_Barrier(world);
      double start = MPI_Wtime();
      if (ffield) {
        compute_sd_vectors_ffield();
      } else {
        compute_sd_vectors();
      }
      compute_macro_matrices();
      MPI_Barrier(world);
      if (timer_flag && (comm->me == 0))
        utils::logmesg(lmp, "SD-vector and macro matrices time: {:.4g} s\n", MPI_Wtime() - start);
    }
  }
  // serial block Jacobi preconditioner
  if (bj_size > 0) build_block_jacobi();

  // initial charges and b vector
  update_charges();

  // write to files, ordered by group
  if (write_vec) {
    memset(potential_i, 0, atom->nmax * sizeof(double));
    elyt_vector->compute_vector(potential_i);
    if (force->newton_pair) comm->reverse_comm(this);
    buffer_and_gather(potential_i, potential_iele);
    if (comm->me == 0) {
      auto f_vec = fopen(output_file_vec.c_str(), "w");
      if (f_vec == nullptr)
        error->one(FLERR, "Cannot open vector file {}: {}", output_file_vec, utils::getsyserror());
      std::vector<std::vector<double>> vec(ngroup, std::vector<double>(1));
      for (int i = 0; i < ngroup; i++) vec[group_idx[i]][0] = potential_iele[i];
      write_to_file(f_vec, taglist_bygroup, vec);
      fclose(f_vec);
    }
  }

  if (write_inv) {
    if (comm->me == 0) {
      auto f_inv = fopen(output_file_inv.c_str(), "w");
      if (f_inv == nullptr)
        error->one(FLERR, "Cannot open capacitance matrix file {}: {}", output_file_inv,
                   utils::getsyserror());
      write_to_file(f_inv, taglist_bygroup, order_matrix(group_idx, capacitance));
      fclose(f_inv);
    }
  }
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::setup_pre_reverse(int eflag, int vflag)
{
  if (pair->did_tally_callback() && (comm->me == 0))
    error->warning(FLERR, "Computation of virials in fix {} is incompatible with TALLY package", style);
  // correct forces for initial timestep
  ev_init(eflag, vflag);
  gausscorr(eflag, vflag, true);
  self_energy(eflag);
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::invert()
{
  assert(algo == Algo::MATRIX_INV);
  MPI_Barrier(world);
  double invert_time = MPI_Wtime();
  if (timer_flag && (comm->me == 0)) utils::logmesg(lmp, "CONP inverting matrix\n");
  int m = ngroup, n = ngroup, lda = ngroup;
  std::vector<int> ipiv(ngroup);
  int const lwork = ngroup * ngroup;
  std::vector<double> work(lwork);

  int info_rf, info_ri;
  dgetrf_(&m, &n, &capacitance[0][0], &lda, &ipiv.front(), &info_rf);
  dgetri_(&n, &capacitance[0][0], &lda, &ipiv.front(), &work.front(), &lwork, &info_ri);
  if (info_rf != 0 || info_ri != 0) error->all(FLERR, "CONP matrix inversion failed!");
  MPI_Barrier(world);
  if (timer_flag && (comm->me == 0))
    utils::logmesg(lmp, "Invert time: {:.4g} s\n", MPI_Wtime() - invert_time);
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::symmetrize()
{
  // S matrix to enforce charge neutrality constraint
  if (read_inv && (comm->me == 0))
    error->warning(FLERR,
                   "Symmetrizing matrix from file. Make sure the provided matrix has not been "
                   "symmetrized yet.");
  assert(algo == Algo::MATRIX_INV);
  std::vector<double> AinvE(ngroup, 0.);
  double EAinvE = 0.0;
  for (int i = 0; i < ngroup; i++) {
    double AinvEtmp = 0.0;
    for (int j = 0; j < ngroup; j++) { AinvEtmp += capacitance[i][j]; }
    AinvE[i] = AinvEtmp;    // use temp accumulator to enable vectorization
    EAinvE += AinvE[i];
  }
  for (int i = 0; i < ngroup; i++) {
    double iAinvE = AinvE[i];
    for (int j = 0; j < ngroup; j++) { capacitance[i][j] -= AinvE[j] * iAinvE / EAinvE; }
  }
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::setup_pre_exchange()    // create_taglist
{
  nlocalele_outdated = 1;    // force regather
                             //
  if (!matrix_algo) return;

  int *mask = atom->mask;
  int const nlocal = atom->nlocal;
  int const nprocs = comm->nprocs;
  tagint *tag = atom->tag;

  delete[] recvcounts;
  delete[] displs;
  recvcounts = new int[nprocs];
  displs = new int[nprocs];

  // assign a tag to each matrix index sorted by group and by tag
  taglist_bygroup = std::vector<tagint>();
  nlocalele = 0;
  for (int gbit : group_bits) {
    std::vector<tagint> taglist_local_group;
    for (int i = 0; i < nlocal; i++) {
      if (mask[i] & gbit) {
        taglist_local_group.push_back(tag[i]);
        nlocalele++;
      }
    }
    // gather from all cpus for this group
    int gnum_local = taglist_local_group.size();
    MPI_Allgather(&gnum_local, 1, MPI_INT, recvcounts, 1, MPI_INT, world);
    displs[0] = 0;
    for (int i = 1; i < nprocs; i++) { displs[i] = displs[i - 1] + recvcounts[i - 1]; }
    int const gnum = displs[nprocs - 1] + recvcounts[nprocs - 1];
    std::vector<tagint> taglist_all(gnum);
    MPI_Allgatherv(&taglist_local_group.front(), gnum_local, MPI_LMP_TAGINT, &taglist_all.front(),
                   recvcounts, displs, MPI_LMP_TAGINT, world);
    std::sort(taglist_all.begin(), taglist_all.end());
    for (tagint t : taglist_all) taglist_bygroup.push_back(t);
  }

  // taglist only sorted by tag not group, same order as in computes
  taglist = taglist_bygroup;
  std::sort(taglist.begin(), taglist.end());

  tag_to_iele = std::unordered_map<tagint, int>();
  tag_to_iele.reserve(taglist.size());
  for (size_t i = 0; i < taglist.size(); i++) {
    tag_to_iele.insert(std::pair<tagint, int>(taglist[i], i));
  }

  // group_idx allows mapping a vector that is sorted by taglist to being
  // ordered by taglist_bygroup
  group_idx = std::vector<tagint>(taglist_bygroup.size());
  for (std::size_t i{0}; i < taglist_bygroup.size(); i++) {
    group_idx[i] = (tagint) tag_to_iele[taglist_bygroup[i]];
  }

  // if memory_usage > 0.5 GiB, warn with expected usage
  double mem_needed = memory_usage();
  mem_needed /= (1024 * 1024 * 1024);    // convert to GiB
  if ((mem_needed > 0.5) && (comm->me == 0))
    error->warning(FLERR,
                   "Please ensure there is sufficient memory for fix {} "
                   "(anticipated usage is at least {:.1f} GiB per proc)",
                   style, mem_needed);
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::pre_force(int)
{
  update_charges();
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::pre_reverse(int eflag, int vflag)
{
  ev_init(eflag, vflag);
  gausscorr(eflag, vflag, true);
  self_energy(eflag);
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::compute_sd_vectors()
{
  assert(algo == Algo::MATRIX_INV);
  for (int g = 0; g < num_of_groups; g++) {
    for (int j = 0; j < ngroup; j++) {
      if (iele_to_group[j] == g) {
        for (int k = 0; k < ngroup; k++) { sd_vectors[g][k] += capacitance[k][j] * evscale; }
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::compute_sd_vectors_ffield()
{
  assert(algo == Algo::MATRIX_INV);
  double **x = atom->x;
  int *mask = atom->mask;
  tagint *tag = atom->tag;
  double zprd = domain->prd[2];
  for (int i = 0; i < atom->nlocal; i++) {
    if (mask[i] & groupbit) {
      int const i_iele = tag_to_iele[tag[i]];
      double const zprd_offset = (mask[i] & group_bits[top_group]) ? 0.0 : 1.0;
      double const evscale_elez = evscale * (x[i][2] / zprd + zprd_offset);
      for (int g = 0; g < num_of_groups; g++) {
        double gmult = (g == top_group) ? -1.0 : 1.0;
        for (int k = 0; k < ngroup; k++) {
          sd_vectors[g][k] += gmult * capacitance[k][i_iele] * evscale_elez;
        }
      }
    }
  }
  for (int g = 0; g < num_of_groups; g++) {
    MPI_Allreduce(MPI_IN_PLACE, &sd_vectors[g].front(), ngroup, MPI_DOUBLE, MPI_SUM, world);
  }
}

/* ---------------------------------------------------------------------- */

int FixElectrodeConp::get_top_group()
{
  double *zmax = new double[num_of_groups];
  double **x = atom->x;
  for (int g = 0; g < num_of_groups; g++) { zmax[g] = domain->boxlo[2]; }
  int *mask = atom->mask;
  for (int i = 0; i < atom->nlocal; i++) {
    for (int g = 0; g < num_of_groups; g++) {
      if (mask[i] & group_bits[g]) {
        if (x[i][2] > zmax[g]) zmax[g] = x[i][2];
      }
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, zmax, num_of_groups, MPI_DOUBLE, MPI_MAX, world);
  int gmax = 0;
  for (int g = 0; g < num_of_groups; g++) { gmax = (zmax[g] > zmax[gmax]) ? g : gmax; }
  delete[] zmax;
  return gmax;
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::update_charges()
{
  n_call++;
  MPI_Barrier(world);
  double start = MPI_Wtime();
  if (atom->nmax > nmax) {
    memory->destroy(potential_i);
    nmax = atom->nmax;
    memory->create(potential_i, nmax, "FixElectrode:potential_i");
  }

  double *q = atom->q;
  gather_list_iele();
  pre_update();
  auto q_local = std::vector<double>(nlocalele, 0.);
  if (algo == Algo::MATRIX_INV) {
    std::fill(sb_charges.begin(), sb_charges.end(), 0.);
    memset(potential_i, 0, atom->nmax * sizeof(double));
    elyt_vector->compute_vector(potential_i);
    if (force->newton_pair) comm->reverse_comm(this);
    buffer_and_gather(potential_i, potential_iele);
    MPI_Barrier(world);
    double mult_start = MPI_Wtime();
    for (int i_iele = 0; i_iele < nlocalele; i_iele++) {
      double q_tmp = 0;
      int const iele = list_iele[i_iele];
      double *_noalias caprow = capacitance[iele];
      for (int j = 0; j < ngroup; j++) { q_tmp -= caprow[j] * potential_iele[j]; }
      q_local[i_iele] = q_tmp;
      sb_charges[iele_to_group[iele]] += q_tmp;
    }
    MPI_Allreduce(MPI_IN_PLACE, &sb_charges.front(), num_of_groups, MPI_DOUBLE, MPI_SUM, world);
    update_psi();    // use for equal-style and conq
    if (qtotal_var_style != VarStyle::UNSET)
      update_psi_qtotal();    // use for qtotal; same for thermo
    for (int g = 0; g < num_of_groups; g++)
      for (int j = 0; j < nlocalele; j++) q_local[j] += sd_vectors[g][list_iele[j]] * group_psi[g];
    MPI_Barrier(world);
    mult_time += MPI_Wtime() - mult_start;
  } else if (algo == Algo::MATRIX_CG || algo == Algo::CG) {    // conjugate gradient algorithm
    update_psi();                                              // update group_psi if equal-style
    auto b = gather_elevec_local(elyt_vector);
    for (int i = 0; i < nlocalele; i++)
      b[i] -= evscale * group_psi[iele_to_group_local[i]];

    // initial guess: extrapolation if available, else zero
    if (extrap_max > 0 && n_call > 1) {
      q_local.resize(nlocalele);
      apply_extrapolation(q_local);
    } else {
      q_local.assign(nlocalele, 0.);
    }
    q_local = constraint_correction(q_local);
    MPI_Barrier(world);
    double mult_start = MPI_Wtime();
    auto a = ele_ele_interaction(q_local);
    MPI_Barrier(world);
    mult_time += MPI_Wtime() - mult_start;

    auto r = add_nlocalele(b, a);

    // block Jacobi preconditioner availability
    bool const bj_on = (bj_size > 0 && bj_nblocks > 0
                        && (int) bj_factor.size() == bj_nblocks * bj_size * bj_size);

    // ---- deflation setup ----
    std::vector<double> defl_utau;
    defl_use_k = 0;
    if (defl_keep > 0 && ngroup > 0) {
      int defl_steps = defl_keep * 2;
      std::vector<double> basis_large, alpha_l, beta_l;
      double norm_b = 0.;
      int m_actual = lanczos_build_basis(r, b, defl_steps, basis_large, alpha_l, beta_l, norm_b);
      if (m_actual > 0 && norm_b > SMALL) {
        if (minres_init) {
          lanczos_residual_minimizing_update(basis_large, m_actual, alpha_l, beta_l, norm_b,
                                             q_local);
          q_local = constraint_correction(q_local);
          a = ele_ele_interaction(q_local);
          r = add_nlocalele(b, a);
        }
        if (!select_ritz_basis(basis_large, m_actual, defl_keep, alpha_l, beta_l)) {
          defl_k = 0;
          defl_basis.clear();
          defl_au.clear();
          defl_evals.clear();
        }
      } else {
        defl_k = 0;
        defl_basis.clear();
        defl_au.clear();
        defl_evals.clear();
      }

      if (comm->me == 0 && n_call == 1 && defl_keep > 0)
        utils::logmesg(lmp, "Deflation: keep {}, use {}, MINRES init {}\n", defl_keep, defl_use,
                       minres_init ? "on" : "off");
      defl_use_k = (defl_use > 0) ? std::min(defl_use, defl_k) : 0;
      if (defl_use_k > 0) {
        // coarse space is used by the preconditioner only; the initial guess
        // is left to the extrapolation + MINRES update above
        build_deflation_operator(defl_use_k, defl_utau);
      }
    }

    // combined preconditioner: block Jacobi (identity if off) plus the
    // deflation coarse space
    bool const use_pc = (bj_on || defl_use_k > 0);
    auto apply_preconditioner = [&](const std::vector<double> &v) {
      auto zv = bj_on ? apply_block_jacobi(v) : v;
      if (defl_use_k > 0) {
        std::vector<double> coeffs;
        basis_dot_coeffs(v, defl_basis, defl_use_k, coeffs);
        std::vector<double> utau_copy = defl_utau;
        if (solve_small_dense(utau_copy, coeffs, defl_use_k))
          basis_axpy(zv, defl_basis, coeffs, defl_use_k, 1.);
      }
      return zv;
    };

    std::vector<double> z;
    if (use_pc) {
      r = constraint_projection(r);
      z = apply_preconditioner(r);
    }

    auto r_proj = constraint_projection(use_pc ? z : r);
    auto d = r_proj;
    double dot_old = use_pc ? dot_nlocalele(r, z) : dot_nlocalele(r, d);
    double delta = local_norm_inf(r_proj);
    int iter = 0;
    if (comm->me == 0)
      utils::logmesg(lmp, "CG start: ngroup={}, |r_proj|_inf={:.6e}, |r_proj|_2={:.6e}, threshold={:.6e}\n",
                     ngroup, delta, local_norm2(r_proj), cg_threshold);
    for (int k = 0; k < ngroup && delta > cg_threshold; k++, n_cg_step++) {
      iter = k + 1;
      MPI_Barrier(world);
      double mult_start_loop = MPI_Wtime();
      auto y = ele_ele_interaction(d);
      MPI_Barrier(world);
      mult_time += MPI_Wtime() - mult_start_loop;

      auto qk = d;
      auto aqk = y;

      double const dot_rz = use_pc ? dot_nlocalele(r, z) : dot_nlocalele(r, qk);
      double alpha = dot_rz / -dot_nlocalele(qk, aqk);
      q_local = add_nlocalele(q_local, scale_vector(alpha, qk));
      // prepare next step
      if ((k + 1) % 50 == 0) {
        q_local = constraint_correction(q_local);
        a = ele_ele_interaction(q_local);
        r = add_nlocalele(b, a);
      } else {
        r = add_nlocalele(r, scale_vector(alpha, std::move(aqk)));
      }

      double dot_new;
      if (use_pc) {
        r = constraint_projection(r);
        z = apply_preconditioner(r);
        auto p = constraint_projection(z);
        dot_new = dot_nlocalele(r, z);
        d = add_nlocalele(std::move(p), scale_vector(dot_new / dot_old, d));
      } else {
        auto p = constraint_projection(r);
        dot_new = dot_nlocalele(r, p);
        d = add_nlocalele(std::move(p), scale_vector(dot_new / dot_old, d));
      }

      auto r_proj_iter = constraint_projection(r);
      delta = local_norm_inf(r_proj_iter);
      dot_old = dot_new;
      if (comm->me == 0)
        utils::logmesg(lmp, "  CG step {:4d}: |r_proj|_inf = {:.6e}, |r_proj|_2 = {:.6e}\n",
                       iter, delta, local_norm2(r_proj_iter));
    }
    if (comm->me == 0)
      utils::logmesg(lmp, "CG finished: {} steps, final |r|_inf = {:.6e}, threshold = {:.6e}\n",
                     iter, delta, cg_threshold);
    recompute_potential(std::move(b), q_local);

    // Update extrapolation history
    if (extrap_max > 0) update_extrapolation_history(q_local);
    if ((delta > cg_threshold) && (comm->me == 0))
      error->warning(FLERR, "CG threshold not reached");
  } else {
    error->all(FLERR, "This algorithm is not implemented, yet");
  }
  set_charges(std::move(q_local));
  update_time += MPI_Wtime() - start;
}

std::vector<double> FixElectrodeConp::ele_ele_interaction(const std::vector<double> &q_local)
{
  assert((int) q_local.size() == nlocalele);
  assert(algo == Algo::CG || algo == Algo::MATRIX_CG);
  if (algo == Algo::CG) {
    set_charges(q_local);
    return gather_elevec_local(elec_vector);
  } else {
    return times_elastance(gather_ngroup(q_local));
  }
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::set_charges(std::vector<double> q_local)
{
  assert((int) q_local.size() == nlocalele);
  double *q = atom->q;
  for (int i = 0; i < nlocalele; i++) q[atom->map(taglist_local[i])] = q_local[i];
  comm->forward_comm(this);
  intel_pack_buffers();
}

/* ---------------------------------------------------------------------- */

std::vector<double> FixElectrodeConp::gather_elevec_local(ElectrodeVector *vec)
{
  memset(potential_i, 0, atom->nmax * sizeof(double));
  vec->compute_vector(potential_i);
  if (force->newton_pair) comm->reverse_comm(this);
  auto a = std::vector<double>(nlocalele, 0.);
  for (int i = 0; i < nlocalele; i++) a[i] = potential_i[atom->map(taglist_local[i])];
  return a;
}

/* ---------------------------------------------------------------------- */

std::vector<double> FixElectrodeConp::gather_ngroup(std::vector<double> x_local)
{
  auto x = std::vector<double>(ngroup, 0.);
  for (int i = 0; i < nlocalele; i++) {
    int const iele = list_iele[i];
    x[iele] = x_local[i];
  }
  MPI_Allreduce(MPI_IN_PLACE, &x.front(), ngroup, MPI_DOUBLE, MPI_SUM, world);
  return x;
}

/* ----------------------------------------------------------------------
   ensure total electrode charge is 0 if symm and qtotal if qtotal is used
------------------------------------------------------------------------- */

std::vector<double> FixElectrodeConp::constraint_correction(std::vector<double> x)
{
  if (!symm && qtotal_var_style == VarStyle::UNSET) return x;
  if (qtotal_var_style == VarStyle::EQUAL) qtotal = input->variable->compute_equal(qtotal_var_id);

  if (gcd_mode) {
    std::vector<double> sum_g(num_of_groups, 0.);
    std::vector<int> count_g(num_of_groups, 0);
    for (int i = 0; i < nlocalele; i++) {
      int g = iele_to_group_local[i];
      sum_g[g] += x[i];
      count_g[g]++;
    }
    for (int g = 0; g < num_of_groups; g++)
      if (count_g[g] > 0) sum_g[g] /= count_g[g];
    for (int i = 0; i < nlocalele; i++)
      x[i] -= sum_g[iele_to_group_local[i]];
  } else {
    double sum = 0.;
    for (double xi : x) sum += xi;
    MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, world);
    if (qtotal_var_style != VarStyle::UNSET) sum -= qtotal;
    sum /= ngroup;
    for (double &xi : x) xi -= sum;
  }
  return x;
}

/* ----------------------------------------------------------------------
   project into direction that conserves total charge (cf. Gingrich master thesis)
------------------------------------------------------------------------- */

std::vector<double> FixElectrodeConp::constraint_projection(std::vector<double> x)
{
  if (!symm && qtotal_var_style == VarStyle::UNSET) return x;

  if (gcd_mode) {
    std::vector<double> sum_g(num_of_groups, 0.);
    std::vector<int> count_g(num_of_groups, 0);
    for (int i = 0; i < nlocalele; i++) {
      int g = iele_to_group_local[i];
      sum_g[g] += x[i];
      count_g[g]++;
    }
    for (int g = 0; g < num_of_groups; g++)
      if (count_g[g] > 0) sum_g[g] /= count_g[g];
    for (int i = 0; i < nlocalele; i++)
      x[i] -= sum_g[iele_to_group_local[i]];
  } else {
    double sum = 0.;
    for (double xi : x) sum += xi;
    MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, world);
    sum /= ngroup;
    for (double &xi : x) xi -= sum;
  }
  return x;
}

/* ---------------------------------------------------------------------- */

std::vector<double> FixElectrodeConp::scale_vector(double alpha, std::vector<double> x)
{
  for (double &xi : x) xi *= alpha;
  return x;
}

/* ---------------------------------------------------------------------- */

std::vector<double> FixElectrodeConp::add_nlocalele(std::vector<double> a, std::vector<double> b)
{
  assert(((int) a.size() == nlocalele) && ((int) b.size() == nlocalele));
  for (int i = 0; i < nlocalele; i++) a[i] += b[i];
  return a;
}

/* ---------------------------------------------------------------------- */

double FixElectrodeConp::dot_nlocalele(std::vector<double> a, std::vector<double> b)
{
  assert(((int) a.size() == nlocalele) && ((int) b.size() == nlocalele));
  double out = 0.;
  for (int i = 0; i < nlocalele; i++) out += a[i] * b[i];
  MPI_Allreduce(MPI_IN_PLACE, &out, 1, MPI_DOUBLE, MPI_SUM, world);
  return out;
}

/* ---------------------------------------------------------------------- */

std::vector<double> FixElectrodeConp::times_elastance(std::vector<double> x)
{
  assert((int) x.size() == ngroup);
  auto out = std::vector<double>(nlocalele, 0.);
  for (int i = 0; i < nlocalele; i++) {
    double *_noalias row = elastance[list_iele[i]];
    double oi = 0;
    for (int j = 0; j < ngroup; j++) oi += row[j] * x[j];
    out[i] = oi;
  }
  return out;
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::update_psi()
{
  if (!constraint_input_file.empty()) {
    double t = update->ntimestep * update->dt;
    int nk = (int)constraint_times.size();
    while (constraint_current_key < nk - 1 && constraint_times[constraint_current_key + 1] <= t)
      constraint_current_key++;
    if (constraint_current_key >= nk - 1) {
      for (int g = 0; g < num_of_groups; g++)
        group_psi[g] = constraint_vals[nk - 1][g];
    } else {
      double t0 = constraint_times[constraint_current_key];
      double t1 = constraint_times[constraint_current_key + 1];
      double frac = (t - t0) / (t1 - t0);
      for (int g = 0; g < num_of_groups; g++)
        group_psi[g] = constraint_vals[constraint_current_key][g] * (1.0 - frac) +
                       constraint_vals[constraint_current_key + 1][g] * frac;
    }
    return;
  }

  for (int g = 0; g < num_of_groups; g++) {
    if (group_psi_var_styles[g] == VarStyle::CONST)
      group_psi[g] = group_psi_const[g];
    else
      group_psi[g] = input->variable->compute_equal(group_psi_var_ids[g]);
  }
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::update_psi_qtotal()
{
  if (qtotal_var_style == VarStyle::EQUAL) qtotal = input->variable->compute_equal(qtotal_var_id);
  double q_current = 0.;
  for (int i = 0; i < num_of_groups; i++) {
    q_current += sb_charges[i];
    for (int j = 0; j < num_of_groups; j++) q_current += macro_capacitance[i][j] * group_psi[j];
  }
  double add_psi = (qtotal - q_current) / macro_capacitance_sum;
  for (int i = 0; i < num_of_groups; i++) group_psi[i] += add_psi;
}
/* ---------------------------------------------------------------------- */

void FixElectrodeConp::compute_macro_matrices()
{
  assert(algo == Algo::MATRIX_INV);
  macro_capacitance =
      std::vector<std::vector<double>>(num_of_groups, std::vector<double>(num_of_groups));
  for (int g = 0; g < num_of_groups; g++) {
    for (int k = 0; k < ngroup; k++) { macro_capacitance[iele_to_group[k]][g] += sd_vectors[g][k]; }
  }

  if (symm) {
    // scaling with C[0][0] improves numerical stability
    double scalar = macro_capacitance[0][0];
    macro_capacitance.back() = std::vector<double>(num_of_groups, scalar);
  }

  macro_elastance =
      std::vector<std::vector<double>>(num_of_groups, std::vector<double>(num_of_groups));

  if (num_of_groups == 1) {
    macro_elastance[0][0] = 1 / macro_capacitance[0][0];
  } else if (num_of_groups == 2) {
    double const det = macro_capacitance[0][0] * macro_capacitance[1][1] -
        macro_capacitance[0][1] * macro_capacitance[1][0];
    if (fabs(det) < SMALL) error->all(FLERR, "ELECTRODE macro matrix inversion failed!");
    double const detinv = 1 / det;
    macro_elastance[0][0] = macro_capacitance[1][1] * detinv;
    macro_elastance[1][1] = macro_capacitance[0][0] * detinv;
    macro_elastance[0][1] = -macro_capacitance[0][1] * detinv;
    macro_elastance[1][0] = -macro_capacitance[1][0] * detinv;
  } else {
    int m = num_of_groups;
    int n = m, lda = m;
    std::vector<int> ipiv(m);
    int const lwork = m * m;
    std::vector<double> work(lwork);
    std::vector<double> tmp(lwork);

    for (int i = 0; i < num_of_groups; i++) {
      for (int j = 0; j < num_of_groups; j++) {
        int idx = i * num_of_groups + j;
        tmp[idx] = macro_capacitance[i][j];
      }
    }

    int info_rf, info_ri;
    dgetrf_(&m, &n, &tmp.front(), &lda, &ipiv.front(), &info_rf);
    dgetri_(&n, &tmp.front(), &lda, &ipiv.front(), &work.front(), &lwork, &info_ri);
    if (info_rf != 0 || info_ri != 0) error->all(FLERR, "ELECTRODE macro matrix inversion failed!");
    for (int i = 0; i < num_of_groups; i++) {
      for (int j = 0; j < num_of_groups; j++) {
        int idx = i * num_of_groups + j;
        macro_elastance[i][j] = tmp[idx];
      }
    }
  }

  macro_capacitance_sum = 0.;
  for (int i = 0; i < num_of_groups; i++)
    for (int j = 0; j < num_of_groups; j++) macro_capacitance_sum += macro_capacitance[i][j];
}

/* ---------------------------------------------------------------------- */

double FixElectrodeConp::compute_scalar()
{
  return potential_energy();
}

/* ---------------------------------------------------------------------- */

double FixElectrodeConp::compute_vector(int i)
{
  return group_psi[i];
}

/* ---------------------------------------------------------------------- */

double FixElectrodeConp::compute_array(int i, int j)
{
  if (j == 0)
    return sb_charges[i];
  else if (j <= num_of_groups)
    return macro_capacitance[i][j - 1];
  else if (j <= 2 * num_of_groups)
    return macro_elastance[i][j - num_of_groups - 1];
  else
    return 0.;    // avoid -Wreturn-type warning
}

/* ---------------------------------------------------------------------- */

double FixElectrodeConp::potential_energy()
{
  // corrections to energy due to potential psi
  double const qqrd2e = force->qqrd2e;
  int const nlocal = atom->nlocal;
  int *mask = atom->mask;
  double *q = atom->q;
  double energy = 0;
  for (int i = 0, iele = 0; i < nlocal; i++) {
    if (groupbit & mask[i]) {
      energy -= qqrd2e * q[i] * group_psi[iele_to_group_local[iele]] * evscale;
      iele++;
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &energy, 1, MPI_DOUBLE, MPI_SUM, world);
  return energy;
}
/* ---------------------------------------------------------------------- */

double FixElectrodeConp::self_energy(int eflag)
{
  // corrections to energy due to self interaction
  double const qqrd2e = force->qqrd2e;
  int const nlocal = atom->nlocal;
  double const pre = 1. / sqrt(MY_2PI) * qqrd2e;
  int *mask = atom->mask;
  int *type = atom->type;
  double *q = atom->q;
  double energy = 0;
  for (int i = 0; i < nlocal; i++) {
    if (groupbit & mask[i]) {
      double const q2 = q[i] * q[i];
      double ieta = etaflag ? atom->dvector[eta_index][i] : eta;
      double e = ieta * pre * q2;
      if (tfflag && (groupbit & mask[i])) e += 0.5 * qqrd2e * q2 * tf_types[type[i]];
      energy += e;
      if (eflag) {
        force->pair->ev_tally(i, i, nlocal, force->newton_pair, 0., e, 0, 0, 0,
                              0);    // 0 evdwl, 0 fpair, 0 delxyz
      }
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &energy, 1, MPI_DOUBLE, MPI_SUM, world);
  return energy;
}

/* ---------------------------------------------------------------------- */

double FixElectrodeConp::gausscorr(int eflag, int vflag, bool fflag)
{
  // correction to short range interaction due to eta

  double const qqrd2e = force->qqrd2e;
  int const nlocal = atom->nlocal;
  int *mask = atom->mask;
  double *q = atom->q;
  double **x = atom->x;
  double **f = atom->f;
  int *type = atom->type;
  int newton_pair = force->newton_pair;
  int inum = vec_neighlist->inum;
  int *ilist = vec_neighlist->ilist;
  int *numneigh = vec_neighlist->numneigh;
  int **firstneigh = vec_neighlist->firstneigh;
  double energy_sr = 0.;
  for (int ii = 0; ii < inum; ii++) {
    int i = ilist[ii];
    bool i_in_ele = groupbit & mask[i];
    double qtmp = q[i];
    double xtmp = x[i][0];
    double ytmp = x[i][1];
    double ztmp = x[i][2];
    double const eta_i = etaflag ? atom->dvector[eta_index][i] : eta;
    int itype = type[i];
    int *jlist = firstneigh[i];
    int jnum = numneigh[i];

    for (int jj = 0; jj < jnum; jj++) {
      int const j = jlist[jj] & NEIGHMASK;
      bool j_in_ele = groupbit & mask[j];
      if (!(i_in_ele || j_in_ele)) continue;

      double delx = xtmp - x[j][0];
      double dely = ytmp - x[j][1];
      double delz = ztmp - x[j][2];
      double rsq = delx * delx + dely * dely + delz * delz;
      int jtype = type[j];

      if (rsq < force->pair->cutsq[itype][jtype]) {
        double const eta_j = etaflag ? atom->dvector[eta_index][j] : eta;
        double eta_ij;
        if (i_in_ele && j_in_ele)
          eta_ij = eta_i * eta_j / sqrt(eta_i * eta_i + eta_j * eta_j);
        else if (i_in_ele)
          eta_ij = eta_i;
        else {
          assert(j_in_ele);
          eta_ij = eta_j;
        }
        double r2inv = 1.0 / rsq;
        double r = sqrt(rsq);
        double erfc_etar = 0.;
        double derfcr = ElectrodeMath::safe_derfcr(eta_ij * r, erfc_etar);
        double prefactor = qqrd2e * qtmp * q[j] / r;
        energy_sr -= prefactor * erfc_etar;

        double fpair = prefactor * derfcr * r2inv;
        if (fflag) {
          f[i][0] += delx * fpair;
          f[i][1] += dely * fpair;
          f[i][2] += delz * fpair;
          if (newton_pair || j < nlocal) {
            f[j][0] -= delx * fpair;
            f[j][1] -= dely * fpair;
            f[j][2] -= delz * fpair;
          }
        }
        if (eflag) {
          double ecoul = -prefactor * erfc_etar;
          force->pair->ev_tally(i, j, nlocal, newton_pair, 0., ecoul, 0., 0., 0., 0.);
        }
        if (vflag) v_tally(i, j, nlocal, newton_pair, fpair, delx, dely, delz);
      }
    }
  }

  MPI_Allreduce(MPI_IN_PLACE, &energy_sr, 1, MPI_DOUBLE, MPI_SUM, world);
  return energy_sr;
}

/* ---------------------------------------------------------------------- */

FixElectrodeConp::~FixElectrodeConp()
{
  if (comm->me == 0) {
    try {
      if (timer_flag) {
        utils::logmesg(lmp, "Multiplication time: {:.4g} s\n", mult_time);
        utils::logmesg(lmp, "Update time: {:.4g} s\n", update_time);
      }
      if (algo == Algo::CG || algo == Algo::MATRIX_CG)
        utils::logmesg(lmp, "Average conjugate gradient steps: {:.4g}\n", n_cg_step * 1. / n_call);
    } catch (std::exception &) {
    }
  }

  if (modify->get_fix_by_id(id)) atom->delete_callback(id, Atom::GROW);

  delete[] recvcounts;
  delete[] displs;
  if (matrix_algo) {
    memory->destroy(iele_gathered);
    memory->destroy(buf_gathered);
    memory->destroy(potential_iele);
  }
  memory->destroy(potential_i);

  delete elyt_vector;
  memory->destroy(elastance);
  memory->destroy(capacitance);
  if (need_elec_vector) delete elec_vector;
}

/* ---------------------------------------------------------------------- */

int FixElectrodeConp::setmask()
{
  int mask = 0;
  mask |= FixConst::PRE_EXCHANGE;
  mask |= FixConst::POST_NEIGHBOR;
  mask |= FixConst::PRE_FORCE;
  mask |= FixConst::PRE_REVERSE;
  //mask |= THERMO_ENERGY;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::write_to_file(FILE *file, const std::vector<tagint> &tags,
                                     const std::vector<std::vector<double>> &mat)
{
  for (const auto &t : tags) fmt::print(file, "{:20}", t);
  fputs("\n", file);
  for (const auto &vec : mat) {
    for (const auto &x : vec) fmt::print(file, "{:20.11e}", x);
    fputs("\n", file);
  }
}

/*----------------------------------------------------------------------- */

void FixElectrodeConp::read_from_file(const std::string &input_file, double **array,
                                      const std::string &filetype)
{
  if (comm->me == 0) {
    std::vector<std::vector<double>> matrix;
    std::vector<tagint> tags;
    try {
      TextFileReader reader(input_file, filetype);
      int bufsize = ngroup * 20 + 4;
      reader.set_bufsize(bufsize > 100 ? bufsize : 100);

      // get line with tags
      auto values = reader.next_values(ngroup);
      for (int i = 0; i < ngroup; ++i) tags.push_back(values.next_tagint());

      std::vector<double> a_line;
      for (int i = 0; i < ngroup; ++i) {
        a_line.clear();
        values = reader.next_values(ngroup);
        for (int j = 0; j < ngroup; ++j) a_line.push_back(values.next_double());
        matrix.push_back(a_line);
      }
    } catch (std::exception &e) {
      error->one(FLERR, "Error parsing {} file: {}", filetype, e.what());
    }

    std::vector<tagint> idx;
    for (const auto &t : taglist) {
      for (std::size_t i = 0; i < tags.size(); i++) {
        if (t == tags[i]) {
          idx.push_back(i);
          break;
        }
      }
    }
    if ((bigint) idx.size() != ngroup)
      error->all(FLERR, "Read tags do not match taglist of fix {}", style);
    for (bigint i = 0; i < ngroup; i++) {
      bigint const ii = idx[i];
      for (bigint j = 0; j < ngroup; j++) array[i][j] = matrix[ii][idx[j]];
    }
  }
  MPI_Bcast(&array[0][0], ngroup * ngroup, MPI_DOUBLE, 0, world);
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::request_etypes_neighlists()
{
  int const ntypes = atom->ntypes;
  // construct etypes
  int *mask = atom->mask;
  int *type = atom->type;
  auto elec = std::vector<int>(ntypes, 0);
  auto elyt = std::vector<int>(ntypes, 0);
  for (int i = 0; i < atom->nlocal; i++) {
    if (mask[i] & groupbit)
      elec[type[i] - 1] += 1;
    else
      elyt[type[i] - 1] += 1;
  }
  MPI_Allreduce(MPI_IN_PLACE, &elec.front(), ntypes, MPI_INT, MPI_SUM, world);
  MPI_Allreduce(MPI_IN_PLACE, &elyt.front(), ntypes, MPI_INT, MPI_SUM, world);
  etypes.clear();
  for (int i = 0; i < ntypes; i++) {
    if (!elec[i] == !elyt[i]) error->all(FLERR, "Types overlap, cannot use etypes keyword");
    if (elec[i]) etypes.push_back(i + 1);
  }
  // construct skip arrays
  int *iskip_mat = new int[ntypes + 1];
  int *iskip_vec = new int[ntypes + 1];
  int **ijskip_mat;
  memory->create(ijskip_mat, ntypes + 1, ntypes + 1, "fixelectrode:ijskip_mat");
  int **ijskip_vec;
  memory->create(ijskip_vec, ntypes + 1, ntypes + 1, "fixelectrode:ijskip_vec");
  for (int itype = 1; itype <= ntypes; ++itype) {
    // itype is 1-indexed -- follow LAMMPS convention
    iskip_mat[itype] = 1;    // alist skips all except etypes by default
    iskip_vec[itype] = 0;
    for (int jtype = 1; jtype <= ntypes; ++jtype) { ijskip_mat[itype][jtype] = 1; }
  }
  for (int etype : etypes) {
    iskip_mat[etype] = 0;
    ijskip_mat[etype][etype] = 0;
  }
  // now, iskip_mat[itype] == 0 iff etype
  // set ijskip_vec[itype][jtype] == 0 if (i is etype XOR j is etype)
  for (int itype = 1; itype <= ntypes; ++itype) {
    for (int jtype = 1; jtype <= ntypes; ++jtype) {
      bool ele_and_sol = (iskip_mat[itype] != iskip_mat[jtype]);
      ijskip_vec[itype][jtype] = (ele_and_sol) ? 0 : 1;
    }
  }

  if (need_array_compute) {
    auto matReq = neighbor->add_request(this, NeighConst::REQ_OCCASIONAL);
    matReq->set_skip(iskip_mat, ijskip_mat);
    matReq->set_id(1);
    if (intelflag) matReq->enable_intel();
  } else if (need_elec_vector) {
    auto matReq = neighbor->add_request(this);
    matReq->set_skip(iskip_mat, ijskip_mat);
    matReq->set_id(1);
    if (intelflag) matReq->enable_intel();
  } else {
    delete[] iskip_mat;
    memory->destroy(ijskip_mat);
  }

  auto vecReq = neighbor->add_request(this);
  vecReq->set_skip(iskip_vec, ijskip_vec);
  vecReq->set_id(2);
  if (intelflag) vecReq->enable_intel();
}

int FixElectrodeConp::pack_exchange(int i, double * /* buf */)
{
  if (atom->mask[i] & groupbit) {
    nlocalele_outdated = 1;
    nlocalele--;    // decrement nlocalele if we are packing away a particle
  }
  return 0;
}

int FixElectrodeConp::unpack_exchange(int nlocal, double * /* buf */)
{
  if (atom->mask[nlocal] & groupbit) {    // this should work
    nlocalele_outdated = 1;
    nlocalele++;    // increment nlocalele if we are unpacking a particle
  }
  return 0;
}

void FixElectrodeConp::gather_list_iele()
{
  MPI_Allreduce(MPI_IN_PLACE, &nlocalele_outdated, 1, MPI_INT, MPI_SUM, world);
  if (nlocalele_outdated == 0) return;

  int *mask = atom->mask;
  tagint *tag = atom->tag;
  int const nlocal = atom->nlocal;
  if (matrix_algo) {
    list_iele.clear();
    list_iele.reserve(nlocalele);
  }
  taglist_local.clear();
  iele_to_group_local.clear();
  for (int i = 0; i < nlocal; i++) {
    if (mask[i] & groupbit) {
      tagint const t = tag[i];
      if (matrix_algo) list_iele.push_back(tag_to_iele[t]);
      taglist_local.push_back(t);
      for (int g = 0; g < num_of_groups; g++)
        if (mask[i] & group_bits[g]) iele_to_group_local.push_back(g);
    }
  }
  nlocalele = static_cast<int>(taglist_local.size());    // just for safety
  assert((int) iele_to_group_local.size() == nlocalele);

  if (matrix_algo) {
    MPI_Allgather(&nlocalele, 1, MPI_INT, recvcounts, 1, MPI_INT, world);
    displs[0] = 0;
    int const nprocs = comm->nprocs;
    for (int i = 1; i < nprocs; i++) { displs[i] = displs[i - 1] + recvcounts[i - 1]; }

    MPI_Allgatherv(&list_iele[0], nlocalele, MPI_INT, iele_gathered, recvcounts, displs, MPI_INT,
                   world);
  }
  nlocalele_outdated = 0;
}

void FixElectrodeConp::gather_elevec(double *elevec)
{
  assert(matrix_algo);
  MPI_Allgatherv(&buf_iele[0], nlocalele, MPI_DOUBLE, buf_gathered, recvcounts, displs, MPI_DOUBLE,
                 world);

  for (int i = 0; i < ngroup; i++) { elevec[iele_gathered[i]] = buf_gathered[i]; }
}

void FixElectrodeConp::buffer_and_gather(double *ivec, double *elevec)
{
  assert(matrix_algo);
  buf_iele.reserve(nlocalele);    // avoid unexpected reallocs
  for (int i_iele = 0; i_iele < nlocalele; i_iele++) {
    buf_iele[i_iele] = ivec[atom->map(taglist[list_iele[i_iele]])];
  }
  gather_elevec(elevec);
}

double FixElectrodeConp::memory_usage()
{
  int const nprocs = comm->nprocs;
  int const nmax = atom->nmax;
  double bytes = 0.0;
  bytes += nmax * (sizeof(double));    // potential_i
  if (matrix_algo) {
    bytes += ngroup * (sizeof(int) + 2 * sizeof(double));    // iele_gathered, buf_gathered, pot
    bytes += ngroup * ngroup * sizeof(double);               // capacitance or elastance
    bytes += list_iele.capacity() * sizeof(int);
    bytes += buf_iele.capacity() * sizeof(double);
    bytes += nprocs * (2 * sizeof(int));                               // displs, recvcounts
    bytes += (tag_to_iele.size() * (sizeof(int) + sizeof(void *)) +    // data list
              tag_to_iele.bucket_count() * (sizeof(void *) + sizeof(size_t)));    // bucket index
    bytes += taglist.capacity() * sizeof(tagint);
    bytes += iele_to_group.capacity() * sizeof(int);
  }
  bytes += taglist_local.capacity() * sizeof(tagint);
  bytes += iele_to_group_local.capacity() * sizeof(int);

  return bytes;
}

/* ---------------------------------------------------------------------- */

int FixElectrodeConp::pack_reverse_comm(int n, int first, double *buf)
{
  int m = 0;
  int last = first + n;
  for (int i = first; i < last; i++) { buf[m++] = potential_i[i]; }

  return m;
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::unpack_reverse_comm(int n, int *list, double *buf)
{
  for (int i = 0; i < n; i++) { potential_i[list[i]] += buf[i]; }
}

/* ---------------------------------------------------------------------- */

int FixElectrodeConp::pack_forward_comm(int n, int *list, double *buf, int /*pbc_flag*/,
                                        int * /*pbc*/)
{
  int m = 0;
  for (int i = 0; i < n; i++) {
    int const j = list[i];
    buf[m++] = atom->q[j];
  }
  return m;
}

/* ---------------------------------------------------------------------- */

void FixElectrodeConp::unpack_forward_comm(int n, int first, double *buf)
{
  int const last = first + n;
  for (int i = first, m = 0; i < last; i++) atom->q[i] = buf[m++];
}

/* ----------------------------------------------------------------------
   Tally virial of pair interactions in pre_reverse. This cannot be done with pair->ev_tally()
   because compute_fdotr is called before pre_reverse, i.e. Virials need to be tallied even if fdotr
   is used.
------------------------------------------------------------------------- */

void FixElectrodeConp::v_tally(int i, int j, int nlocal, int newton_pair, double fpair, double delx,
                               double dely, double delz)
{
  double v[6];
  if (vflag_either) {
    v[0] = delx * delx * fpair;
    v[1] = dely * dely * fpair;
    v[2] = delz * delz * fpair;
    v[3] = delx * dely * fpair;
    v[4] = delx * delz * fpair;
    v[5] = dely * delz * fpair;

    if (vflag_global) {
      if (newton_pair) {
        virial[0] += v[0];
        virial[1] += v[1];
        virial[2] += v[2];
        virial[3] += v[3];
        virial[4] += v[4];
        virial[5] += v[5];
      } else {
        if (i < nlocal) {
          virial[0] += 0.5 * v[0];
          virial[1] += 0.5 * v[1];
          virial[2] += 0.5 * v[2];
          virial[3] += 0.5 * v[3];
          virial[4] += 0.5 * v[4];
          virial[5] += 0.5 * v[5];
        }
        if (j < nlocal) {
          virial[0] += 0.5 * v[0];
          virial[1] += 0.5 * v[1];
          virial[2] += 0.5 * v[2];
          virial[3] += 0.5 * v[3];
          virial[4] += 0.5 * v[4];
          virial[5] += 0.5 * v[5];
        }
      }
    }

    if (vflag_atom) {
      if (newton_pair || i < nlocal) {
        vatom[i][0] += 0.5 * v[0];
        vatom[i][1] += 0.5 * v[1];
        vatom[i][2] += 0.5 * v[2];
        vatom[i][3] += 0.5 * v[3];
        vatom[i][4] += 0.5 * v[4];
        vatom[i][5] += 0.5 * v[5];
      }
      if (newton_pair || j < nlocal) {
        vatom[j][0] += 0.5 * v[0];
        vatom[j][1] += 0.5 * v[1];
        vatom[j][2] += 0.5 * v[2];
        vatom[j][3] += 0.5 * v[3];
        vatom[j][4] += 0.5 * v[4];
        vatom[j][5] += 0.5 * v[5];
      }
    }
  }
}

/* ----------------------------------------------------------------------
   deflation & extrapolation helper functions
------------------------------------------------------------------------- */

double FixElectrodeConp::local_dot(const std::vector<double> &a, const std::vector<double> &b)
{
  assert((int)a.size() == nlocalele && (int)b.size() == nlocalele);
  double sum = 0.;
  for (int i = 0; i < nlocalele; i++) sum += a[i] * b[i];
  return sum;
}

double FixElectrodeConp::local_norm2(const std::vector<double> &v)
{
  double sum = 0.;
  for (int i = 0; i < nlocalele; i++) sum += v[i] * v[i];
  return sqrt(sum);
}

double FixElectrodeConp::local_norm_inf(const std::vector<double> &v)
{
  double maxabs = 0.;
  for (int i = 0; i < nlocalele; i++) maxabs = std::max(maxabs, fabs(v[i]));
  return maxabs;
}

double *FixElectrodeConp::basis_vector(std::vector<double> &basis, int idx)
{
  return basis.data() + static_cast<size_t>(idx) * nlocalele;
}

const double *FixElectrodeConp::basis_vector(const std::vector<double> &basis, int idx) const
{
  return basis.data() + static_cast<size_t>(idx) * nlocalele;
}

void FixElectrodeConp::basis_dot_coeffs(const std::vector<double> &values,
                                        const std::vector<double> &basis, int basis_count,
                                        std::vector<double> &coeffs)
{
  coeffs.assign(basis_count, 0.);
  for (int j = 0; j < basis_count; j++) {
    const double *bj = basis_vector(basis, j);
    for (int i = 0; i < nlocalele; i++) coeffs[j] += values[i] * bj[i];
  }
}

void FixElectrodeConp::basis_axpy(std::vector<double> &values, const std::vector<double> &basis,
                                  const std::vector<double> &coeffs, int basis_count, double scale)
{
  for (int j = 0; j < basis_count; j++) {
    double c = coeffs[j] * scale;
    if (c == 0.) continue;
    const double *bj = basis_vector(basis, j);
    for (int i = 0; i < nlocalele; i++) values[i] += c * bj[i];
  }
}

void FixElectrodeConp::project_against_basis(std::vector<double> &values,
                                             const std::vector<double> &basis, int basis_count)
{
  if (basis_count <= 0) return;
  std::vector<double> coeffs;
  basis_dot_coeffs(values, basis, basis_count, coeffs);
  basis_axpy(values, basis, coeffs, basis_count, -1.);
}

/* ----------------------------------------------------------------------
   symmetric eigenvalue decomposition using Jacobi rotations
   for small matrices (n <= ~10)
   matrix: n x n symmetric (column-major, only lower triangle used)
   evals: output eigenvalues (ascending order from dsyevr convention)
   evecs: output eigenvectors (column-major, evecs[:,i] for eval[i])
------------------------------------------------------------------------- */

bool FixElectrodeConp::symmetric_eigen(const std::vector<double> &matrix, int n,
                                       std::vector<double> &evals, std::vector<double> &evecs)
{
  if (n <= 0 || (int)matrix.size() < n * n) return false;

  // copy matrix and init eigenvectors to identity
  std::vector<double> A = matrix;
  evals.assign(n, 0.);
  evecs.assign(n * n, 0.);
  for (int i = 0; i < n; i++) evecs[i * n + i] = 1.;

  const int max_sweeps = 50;
  for (int sweep = 0; sweep < max_sweeps; sweep++) {
    double max_off = 0.;
    for (int i = 0; i < n; i++)
      for (int j = i + 1; j < n; j++)
        max_off = std::max(max_off, fabs(A[i * n + j]));

    if (max_off < 1e-14) break;

    for (int p = 0; p < n; p++) {
      for (int q = p + 1; q < n; q++) {
        double apq = A[p * n + q];
        if (fabs(apq) < 1e-14) continue;

        double app = A[p * n + p];
        double aqq = A[q * n + q];
        double theta = 0.5 * (app - aqq) / apq;
        double t = 1. / (fabs(theta) + sqrt(theta * theta + 1.));
        if (theta < 0.) t = -t;
        double c = 1. / sqrt(1. + t * t);
        double s = t * c;

        // update A: A' = J^T * A * J
        A[p * n + p] = c * c * app - 2. * s * c * apq + s * s * aqq;
        A[q * n + q] = s * s * app + 2. * s * c * apq + c * c * aqq;
        A[p * n + q] = A[q * n + p] = 0.;

        for (int k = 0; k < n; k++) {
          if (k == p || k == q) continue;
          double akp = k < p ? A[k * n + p] : A[p * n + k];
          double akq = k < q ? A[k * n + q] : A[q * n + k];
          double new_akp = c * akp - s * akq;
          double new_akq = s * akp + c * akq;
          if (k < p) A[k * n + p] = new_akp;
          else A[p * n + k] = new_akp;
          if (k < q) A[k * n + q] = new_akq;
          else A[q * n + k] = new_akq;
        }

        // update eigenvectors: V' = V * J
        for (int k = 0; k < n; k++) {
          double vkp = evecs[k * n + p];
          double vkq = evecs[k * n + q];
          evecs[k * n + p] = c * vkp - s * vkq;
          evecs[k * n + q] = s * vkp + c * vkq;
        }
      }
    }
  }

  // extract eigenvalues from diagonal
  for (int i = 0; i < n; i++) evals[i] = A[i * n + i];

  // sort eigenvalues ascending (match LAPACK convention) and permute eigenvectors
  std::vector<int> idx(n);
  for (int i = 0; i < n; i++) idx[i] = i;
  std::sort(idx.begin(), idx.end(), [&](int a, int b) { return evals[a] < evals[b]; });

  std::vector<double> sorted_evals(n), sorted_evecs(n * n);
  for (int i = 0; i < n; i++) {
    sorted_evals[i] = evals[idx[i]];
    for (int k = 0; k < n; k++) sorted_evecs[k * n + i] = evecs[k * n + idx[i]];
  }
  evals.swap(sorted_evals);
  evecs.swap(sorted_evecs);
  return true;
}

/* ----------------------------------------------------------------------
   solve small dense linear system via Gaussian elimination with pivoting
   matrix is n x n column-major, rhs is length n, solution written to rhs
------------------------------------------------------------------------- */

bool FixElectrodeConp::solve_small_dense(std::vector<double> &matrix, std::vector<double> &rhs,
                                         int n)
{
  if (n <= 0 || (int)matrix.size() < n * n || (int)rhs.size() < n) return false;

  for (int col = 0; col < n; col++) {
    // partial pivot
    int pivot = col;
    double maxv = fabs(matrix[col * n + col]);
    for (int row = col + 1; row < n; row++) {
      double v = fabs(matrix[row * n + col]);
      if (v > maxv) { maxv = v; pivot = row; }
    }
    if (maxv < SMALL) return false;

    if (pivot != col) {
      for (int j = 0; j < n; j++)
        std::swap(matrix[col * n + j], matrix[pivot * n + j]);
      std::swap(rhs[col], rhs[pivot]);
    }

    double inv_piv = 1. / matrix[col * n + col];
    for (int row = col + 1; row < n; row++) {
      double factor = matrix[row * n + col] * inv_piv;
      for (int j = col; j < n; j++)
        matrix[row * n + j] -= factor * matrix[col * n + j];
      rhs[row] -= factor * rhs[col];
    }
  }

  // back substitution
  for (int row = n - 1; row >= 0; row--) {
    double sum = rhs[row];
    for (int col = row + 1; col < n; col++)
      sum -= matrix[row * n + col] * rhs[col];
    rhs[row] = sum / matrix[row * n + row];
  }
  return true;
}

/* ----------------------------------------------------------------------
   polynomial extrapolation of initial guess
   order 2: q = 2*q0 - q1
   order 3: q = 3*q0 - 3*q1 + q2
   order 4: q = 4*q0 - 6*q1 + 4*q2 - q3
------------------------------------------------------------------------- */

void FixElectrodeConp::apply_extrapolation(std::vector<double> &q)
{
  int order = std::min(extrap_max, q_history_count);
  if (order <= 0) return;
  int n = (int)q.size();
  if (order >= 4) {
    for (int i = 0; i < n; i++)
      q[i] = 4. * q_history[0][i] - 6. * q_history[1][i] + 4. * q_history[2][i] -
             q_history[3][i];
  } else if (order >= 3) {
    for (int i = 0; i < n; i++)
      q[i] = 3. * q_history[0][i] - 3. * q_history[1][i] + q_history[2][i];
  } else if (order >= 2) {
    for (int i = 0; i < n; i++)
      q[i] = 2. * q_history[0][i] - q_history[1][i];
  } else {
    for (int i = 0; i < n; i++) q[i] = q_history[0][i];
  }
  constraint_correction(q);
}

/* ----------------------------------------------------------------------
   update charge history for extrapolation
------------------------------------------------------------------------- */

void FixElectrodeConp::update_extrapolation_history(const std::vector<double> &q)
{
  int max_store = std::min(4, std::max(1, extrap_max));
  for (int hist = std::min(max_store - 1, q_history_count); hist >= 1; hist--)
    q_history[hist] = q_history[hist - 1];
  q_history[0] = q;
  q_history_count = std::min(q_history_count + 1, max_store);
}

/* ----------------------------------------------------------------------
   Lanczos iteration to build Krylov basis and tridiagonal matrix
   Returns m_actual (number of basis vectors built)
------------------------------------------------------------------------- */

int FixElectrodeConp::lanczos_build_basis(const std::vector<double> &residual,
                                          const std::vector<double> &b_vec, int defl_steps,
                                          std::vector<double> &basis, std::vector<double> &alpha,
                                          std::vector<double> &beta, double &norm_b)
{
  basis.assign(defl_steps * nlocalele, 0.);
  alpha.assign(defl_steps, 0.);
  beta.assign(defl_steps, 0.);

  double norm_res = local_norm2(residual);
  if (norm_res <= SMALL) {
    norm_b = 0.;
    return 0;
  }
  norm_b = norm_res;

  std::vector<double> prev(nlocalele, 0.);
  std::vector<double> curr = residual;
  double inv_norm = 1. / norm_res;
  for (int i = 0; i < nlocalele; i++) curr[i] *= inv_norm;
  curr = constraint_projection(curr);

  double beta_prev = 0.;
  int m_actual = 0;
  for (int j = 0; j < defl_steps; j++) {
    double *bj = basis_vector(basis, j);
    for (int i = 0; i < nlocalele; i++) bj[i] = curr[i];

    auto w = ele_ele_interaction(curr);
    alpha[j] = local_dot(curr, w);
    for (int i = 0; i < nlocalele; i++)
      w[i] -= alpha[j] * curr[i];
    if (j > 0 && fabs(beta_prev) > SMALL)
      for (int i = 0; i < nlocalele; i++)
        w[i] -= beta_prev * prev[i];

    project_against_basis(w, basis, j + 1);
    project_against_basis(w, basis, j + 1);
    w = constraint_projection(w);

    double bet = local_norm2(w);
    beta[j] = bet;
    m_actual = j + 1;
    if (bet <= SMALL) break;

    prev.swap(curr);
    curr = w;
    double inv_bet = 1. / bet;
    for (int i = 0; i < nlocalele; i++) curr[i] *= inv_bet;
    beta_prev = bet;
  }
  return m_actual;
}

/* ----------------------------------------------------------------------
   MINRES: solve min || T_m y - beta1 e1 || via Givens QR
   T_m is the (m+1) x m augmented tridiagonal from Lanczos
------------------------------------------------------------------------- */

bool FixElectrodeConp::lanczos_minres_coeffs(const std::vector<double> &alpha_l,
                                             const std::vector<double> &beta_l, int m,
                                             double beta1, std::vector<double> &y)
{
  if (m <= 0 || beta1 <= SMALL) return false;
  if ((int)alpha_l.size() < m || (int)beta_l.size() < m) return false;

  int rows = m + 1, cols = m;
  std::vector<double> R(rows * cols, 0.);
  std::vector<double> rhs(rows, 0.);
  rhs[0] = beta1;

  for (int i = 0; i < m; i++) {
    R[i * cols + i] = alpha_l[i];
    if (i + 1 < m) {
      double b = beta_l[i];
      R[i * cols + i + 1] = b;
      R[(i + 1) * cols + i] = b;
    }
  }
  R[m * cols + m - 1] = beta_l[m - 1];

  for (int col = 0; col < cols; col++) {
    for (int row = rows - 1; row >= col + 1; row--) {
      double a = R[(row - 1) * cols + col];
      double b = R[row * cols + col];
      if (fabs(b) <= SMALL) continue;
      double radius = hypot(a, b);
      if (radius <= SMALL) return false;
      double cs = a / radius, sn = b / radius;
      for (int k = col; k < cols; k++) {
        double upper = R[(row - 1) * cols + k];
        double lower = R[row * cols + k];
        R[row * cols + k] = -sn * upper + cs * lower;
        R[(row - 1) * cols + k] = cs * upper + sn * lower;
      }
      double ur = rhs[row - 1], lr = rhs[row];
      rhs[row] = -sn * ur + cs * lr;
      rhs[row - 1] = cs * ur + sn * lr;
    }
  }

  y.assign(m, 0.);
  for (int row = cols - 1; row >= 0; row--) {
    double sum = rhs[row];
    for (int k = row + 1; k < cols; k++)
      sum -= R[row * cols + k] * y[k];
    if (fabs(R[row * cols + row]) <= SMALL) return false;
    y[row] = sum / R[row * cols + row];
  }
  return true;
}

/* ----------------------------------------------------------------------
   update q using MINRES solution from Lanczos basis
------------------------------------------------------------------------- */

void FixElectrodeConp::lanczos_residual_minimizing_update(const std::vector<double> &basis,
                                                          int m_actual,
                                                          const std::vector<double> &alpha,
                                                          const std::vector<double> &beta,
                                                          double norm_b,
                                                          std::vector<double> &q)
{
  std::vector<double> minres_coeffs(m_actual, 0.);
  if (!lanczos_minres_coeffs(alpha, beta, m_actual, norm_b, minres_coeffs)) return;
  std::vector<double> delta(nlocalele, 0.);
  basis_axpy(delta, basis, minres_coeffs, m_actual, 1.);
  delta = constraint_projection(delta);
  // r = b + A q, so the correction to q carries the opposite sign of the
  // correction that would be needed for r = b - A q
  q = add_nlocalele(q, scale_vector(-1., std::move(delta)));
}

/* ----------------------------------------------------------------------
   select Ritz vectors from Lanczos basis via eigendecomposition of T_m
   keep the top defl_keep eigenvectors with largest eigenvalues
------------------------------------------------------------------------- */

bool FixElectrodeConp::select_ritz_basis(const std::vector<double> &basis_large, int m_actual,
                                         int defl_keep, const std::vector<double> &alpha,
                                         const std::vector<double> &beta)
{
  if (defl_keep <= 0 || m_actual <= 0) return false;

  // build full tridiagonal matrix
  std::vector<double> tridiag(m_actual * m_actual, 0.);
  for (int i = 0; i < m_actual; i++) {
    tridiag[i * m_actual + i] = alpha[i];
    if (i + 1 < m_actual) {
      tridiag[i * m_actual + i + 1] = beta[i];
      tridiag[(i + 1) * m_actual + i] = beta[i];
    }
  }

  std::vector<double> evals, evecs;
  if (m_actual == 1) {
    evals = {alpha[0]};
    evecs = {1.};
  } else if (!symmetric_eigen(tridiag, m_actual, evals, evecs)) {
    return false;
  }

  // sort eigenvalues descending, keep top defl_keep
  std::vector<int> idx(m_actual);
  for (int i = 0; i < m_actual; i++) idx[i] = i;
  std::sort(idx.begin(), idx.end(),
            [&](int a, int b) { return evals[a] > evals[b]; });

  int keep = std::min(defl_keep, m_actual);
  defl_evals.resize(keep);
  defl_basis.assign(keep * nlocalele, 0.);

  for (int ki = 0; ki < keep; ki++) {
    int col = idx[ki];
    defl_evals[ki] = evals[col];
    double *db = basis_vector(defl_basis, ki);
    for (int i = 0; i < m_actual; i++) {
      double coeff = evecs[col * m_actual + i];
      const double *src = basis_vector(basis_large, i);
      for (int a = 0; a < nlocalele; a++) db[a] += coeff * src[a];
    }
    // normalize
    double nrm = 0.;
    for (int a = 0; a < nlocalele; a++) nrm += db[a] * db[a];
    if (nrm > SMALL) {
      double inv = 1. / sqrt(nrm);
      for (int a = 0; a < nlocalele; a++) db[a] *= inv;
    }
  }
  defl_k = keep;
  return true;
}

/* ----------------------------------------------------------------------
   build deflation operator: compute AU = A * U and UTAU = U^T * A * U
------------------------------------------------------------------------- */

void FixElectrodeConp::build_deflation_operator(int use_count, std::vector<double> &utau)
{
  defl_au.assign(use_count * nlocalele, 0.);
  for (int j = 0; j < use_count; j++) {
    std::vector<double> uj(basis_vector(defl_basis, j), basis_vector(defl_basis, j) + nlocalele);
    auto auj = ele_ele_interaction(uj);
    double *auj_dst = basis_vector(defl_au, j);
    for (int i = 0; i < nlocalele; i++) auj_dst[i] = auj[i];
  }

  utau.assign(use_count * use_count, 0.);
  for (int i = 0; i < use_count; i++) {
    for (int j = 0; j < use_count; j++) {
      const double *auj = basis_vector(defl_au, j);
      const double *ui = basis_vector(defl_basis, i);
      double s = 0.;
      for (int a = 0; a < nlocalele; a++) s += ui[a] * auj[a];
      utau[i * use_count + j] = s;
    }
  }
  // symmetrize
  for (int i = 0; i < use_count; i++)
    for (int j = i + 1; j < use_count; j++) {
      double avg = 0.5 * (utau[i * use_count + j] + utau[j * use_count + i]);
      utau[i * use_count + j] = utau[j * use_count + i] = avg;
    }
}

/* ----------------------------------------------------------------------
   apply deflation: values -= U * inv(UTAU) * U^T * A * values
------------------------------------------------------------------------- */

bool FixElectrodeConp::apply_deflation_acong_utau(std::vector<double> &values,
                                                  const std::vector<double> &basis,
                                                  const std::vector<double> &au,
                                                  const std::vector<double> &utau, int use_count)
{
  if (use_count <= 0 || (int)basis.size() < use_count * nlocalele
      || (int)au.size() < use_count * nlocalele
      || (int)utau.size() < use_count * use_count)
    return false;

  std::vector<double> coeffs;
  basis_dot_coeffs(values, au, use_count, coeffs);

  std::vector<double> utau_copy = utau;
  if (!solve_small_dense(utau_copy, coeffs, use_count)) return false;

  basis_axpy(values, basis, coeffs, use_count, -1.);
  values = constraint_projection(values);
  return true;
}

/* ----------------------------------------------------------------------
   convenience overload using member defl_basis/defl_au/defl_utau
------------------------------------------------------------------------- */

bool FixElectrodeConp::apply_deflation_acong(std::vector<double> &values,
                                             const std::vector<double> &basis,
                                             const std::vector<double> &au, int use_count)
{
  if (use_count <= 0) return false;
  // build UTAU on the fly and apply
  std::vector<double> utau(use_count * use_count, 0.);
  for (int i = 0; i < use_count; i++)
    for (int j = 0; j < use_count; j++) {
      const double *auj = basis_vector(au, j);
      const double *ui = basis_vector(basis, i);
      double s = 0.;
      for (int a = 0; a < nlocalele; a++) s += ui[a] * auj[a];
      utau[i * use_count + j] = s;
      utau[j * use_count + i] = s;
    }
  return apply_deflation_acong_utau(values, basis, au, utau, use_count);
}

/* ----------------------------------------------------------------------
   fallback deflation using diagonal approximation: values -= U * D^{-1} * U^T * values
------------------------------------------------------------------------- */

bool FixElectrodeConp::apply_deflation_diagonal(std::vector<double> &values,
                                                const std::vector<double> &basis,
                                                const std::vector<double> &evals, int use_count)
{
  if (use_count <= 0 || (int)evals.size() < use_count) return false;

  std::vector<double> coeffs;
  basis_dot_coeffs(values, basis, use_count, coeffs);
  for (int i = 0; i < use_count; i++)
    coeffs[i] = (fabs(evals[i]) > SMALL) ? coeffs[i] / evals[i] : 0.;
  basis_axpy(values, basis, coeffs, use_count, -1.);
  values = constraint_projection(values);
  return true;
}

/* ----------------------------------------------------------------------
   apply deflation to a (q, Aq) pair simultaneously
   uses A-conjugate projection: (q -= U*inv(UTAU)*U^T*Aq, Aq -= AU*inv(UTAU)*U^T*Aq)
------------------------------------------------------------------------- */

bool FixElectrodeConp::apply_deflation_pair(std::vector<double> &q_vec, std::vector<double> &aq_vec,
                                            const std::vector<double> &basis,
                                            const std::vector<double> &au,
                                            const std::vector<double> &utau, int use_count)
{
  if (use_count <= 0) return false;
  std::vector<double> coeffs;
  basis_dot_coeffs(aq_vec, basis, use_count, coeffs);

  std::vector<double> utau_copy = utau;
  if (!solve_small_dense(utau_copy, coeffs, use_count)) return false;

  basis_axpy(q_vec, basis, coeffs, use_count, -1.);
  basis_axpy(aq_vec, au, coeffs, use_count, -1.);
  q_vec = constraint_projection(q_vec);
  aq_vec = constraint_projection(aq_vec);
  return true;
}

/* ----------------------------------------------------------------------
   fallback pair deflation using diagonal approximation
------------------------------------------------------------------------- */

bool FixElectrodeConp::apply_deflation_pair_diagonal(std::vector<double> &q_vec,
                                                     std::vector<double> &aq_vec,
                                                     const std::vector<double> &basis,
                                                     const std::vector<double> &au,
                                                     const std::vector<double> &evals,
                                                     int use_count)
{
  if (use_count <= 0 || (int)evals.size() < use_count) return false;
  std::vector<double> coeffs;
  basis_dot_coeffs(aq_vec, basis, use_count, coeffs);
  for (int i = 0; i < use_count; i++)
    coeffs[i] = (fabs(evals[i]) > SMALL) ? coeffs[i] / evals[i] : 0.;
  basis_axpy(q_vec, basis, coeffs, use_count, -1.);
  basis_axpy(aq_vec, au, coeffs, use_count, -1.);
  q_vec = constraint_projection(q_vec);
  aq_vec = constraint_projection(aq_vec);
  return true;
}

/* ----------------------------------------------------------------------
   coarse correction: q += U * inv(UTAU) * U^T * r
------------------------------------------------------------------------- */

void FixElectrodeConp::add_coarse_correction(std::vector<double> &q,
                                             const std::vector<double> &r,
                                             const std::vector<double> &basis,
                                             const std::vector<double> &utau, int use_count)
{
  if (use_count <= 0) return;
  std::vector<double> coeffs;
  basis_dot_coeffs(r, basis, use_count, coeffs);

  std::vector<double> utau_copy = utau;
  if (!solve_small_dense(utau_copy, coeffs, use_count)) return;

  basis_axpy(q, basis, coeffs, use_count, -1.);
  q = constraint_projection(q);
}

/* ----------------------------------------------------------------------
   recompute residual r = b - A*q
------------------------------------------------------------------------- */

void FixElectrodeConp::recompute_residual(const std::vector<double> &q,
                                          const std::vector<double> &b,
                                          std::vector<double> &r)
{
  auto aq = ele_ele_interaction(q);
  r.assign(nlocalele, 0.);
  r = add_nlocalele(b, aq);
}
/* ----------------------------------------------------------------------
   Single-core block-Jacobi preconditioner, following the GROMACS GPU
   EE-cache implementation (k_fcpm_ee_cache / k_fcpm_ee_factor /
   k_fcpm_ee_block_apply).

   The electrode atoms of every coupled group are sorted by a cxy-style
   grid over the box and consecutive atoms are packed into blocks of
   bj_size atoms.  For each block the diagonal block of the short-range
   elastance matrix (erfc real-space kernel + self energy) is factorized
   with a Cholesky decomposition which is regularized by a Gershgorin-type
   shift and falls back to a diagonal scaling if necessary.  The factors
   are applied as M^-1 to the CG residual.
------------------------------------------------------------------------- */

static bool block_jacobi_cholesky(double *L, int B, int n, double floorval)
{
  for (int i = 0; i < n; i++) {
    for (int j = 0; j <= i; j++) {
      double sum = L[i * B + j];
      for (int k = 0; k < j; k++) sum -= L[i * B + k] * L[j * B + k];
      if (i == j) {
        if (!std::isfinite(sum) || sum <= floorval) return false;
        L[i * B + j] = std::sqrt(sum);
      } else {
        L[i * B + j] = sum / L[j * B + j];
      }
    }
  }
  return true;
}

/* ----------------------------------------------------------------------
   build the cxy-grid blocks and factorize their diagonal blocks
------------------------------------------------------------------------- */

void FixElectrodeConp::build_block_jacobi()
{
  if (bj_size <= 0) return;
  if (comm->nprocs != 1)
    error->all(FLERR, "Block Jacobi is only implemented for serial runs (1 MPI process)");

  MPI_Barrier(world);
  double const start = MPI_Wtime();

  int const B = bj_size;
  int *mask = atom->mask;
  tagint *tag = atom->tag;
  double **x = atom->x;
  int const nlocal = atom->nlocal;

  gather_list_iele();
  if ((bigint) taglist_local.size() != ngroup)
    error->all(FLERR, "Block Jacobi requires all electrode atoms on one process");

  bj_tag_to_slot.clear();
  bj_slot_tag.clear();
  bj_slot_local.assign(taglist_local.size(), -1);
  bj_block_n.clear();
  bj_factor.clear();
  bj_mode.clear();
  bj_shift.clear();

  // collect member atoms of every coupled electrode group
  std::vector<std::vector<int>> group_atoms(num_of_groups);
  for (int g = 0; g < num_of_groups; g++) {
    auto &atoms = group_atoms[g];
    atoms.reserve(nlocal);
    for (int i = 0; i < nlocal; i++)
      if (mask[i] & group_bits[g]) atoms.push_back(i);
  }
  int nblocks = 0;
  for (int g = 0; g < num_of_groups; g++)
    nblocks += (static_cast<int>(group_atoms[g].size()) + B - 1) / B;
  if (nblocks == 0) return;

  bj_nblocks = nblocks;
  bj_slot_tag.assign(static_cast<size_t>(nblocks) * B, static_cast<tagint>(-1));
  bj_block_n.assign(nblocks, 0);

  double const xlo = domain->boxlo[0];
  double const ylo = domain->boxlo[1];
  double const zlo = domain->boxlo[2];
  double const lx = std::max(domain->boxhi[0] - xlo, 1e-12);
  double const ly = std::max(domain->boxhi[1] - ylo, 1e-12);
  double const lz = std::max(domain->boxhi[2] - zlo, 1e-12);

  int block_offset = 0;
  for (int g = 0; g < num_of_groups; g++) {
    auto const &atoms = group_atoms[g];
    int const ng = static_cast<int>(atoms.size());
    if (ng == 0) continue;

    int nx, ny, nz;
    if (bj_nx > 0 && bj_ny > 0) {
      nx = bj_nx;
      ny = bj_ny;
      nz = (bj_nz > 0) ? bj_nz : 1;
    } else {
      // one grid cell per block on average, following the box aspect ratio
      int const nblk = (ng + B - 1) / B;
      double const aspect = lx / ly;
      nx = std::max(1, static_cast<int>(std::lround(std::sqrt(static_cast<double>(nblk) * aspect))));
      ny = std::max(1, (nblk + nx - 1) / nx);
      nz = 1;
    }

    std::vector<std::pair<long long, tagint>> keyed;
    keyed.reserve(ng);
    for (int a : atoms) {
      int ix = static_cast<int>(std::floor((x[a][0] - xlo) / lx * nx));
      int iy = static_cast<int>(std::floor((x[a][1] - ylo) / ly * ny));
      int iz = static_cast<int>(std::floor((x[a][2] - zlo) / lz * nz));
      ix = std::min(std::max(ix, 0), nx - 1);
      iy = std::min(std::max(iy, 0), ny - 1);
      iz = std::min(std::max(iz, 0), nz - 1);
      long long const key = (static_cast<long long>(iz) * ny + iy) * nx + ix;
      keyed.emplace_back(key, tag[a]);
    }
    std::sort(keyed.begin(), keyed.end());

    for (int k = 0; k < ng; k++) {
      int const b = block_offset + k / B;
      int const r = k % B;
      int const slot = b * B + r;
      bj_slot_tag[slot] = keyed[k].second;
      bj_tag_to_slot[keyed[k].second] = slot;
      bj_block_n[b] += 1;
    }
    block_offset += (ng + B - 1) / B;
  }
  bj_nblocks = block_offset;

  for (size_t i = 0; i < taglist_local.size(); i++) {
    auto it = bj_tag_to_slot.find(taglist_local[i]);
    if (it != bj_tag_to_slot.end()) bj_slot_local[i] = it->second;
  }

  // ---- block diagonal of the short-range elastance matrix ----
  std::vector<double> bj_mat(static_cast<size_t>(bj_nblocks) * B * B, 0.0);

  if (mat_neighlist == nullptr)
    error->all(FLERR, "Block Jacobi requires an electrode-electrode neighbor list");
  if (mat_neighlist->occasional) neighbor->build_one(mat_neighlist);

  int const inum = mat_neighlist->inum;
  int *ilist = mat_neighlist->ilist;
  int *numneigh = mat_neighlist->numneigh;
  int **firstneigh = mat_neighlist->firstneigh;

  int *type = atom->type;
  double **cutsq = pair->cutsq;
  double const g_ewald = force->kspace->g_ewald;

  for (int ii = 0; ii < inum; ii++) {
    int const i = ilist[ii];
    if (!(mask[i] & groupbit)) continue;
    auto iti = bj_tag_to_slot.find(tag[i]);
    if (iti == bj_tag_to_slot.end()) continue;
    int const si = iti->second;
    int const bi = si / B;
    double const xi = x[i][0];
    double const yi = x[i][1];
    double const zi = x[i][2];
    double const eta_i = etaflag ? atom->dvector[eta_index][i] : eta;
    int const itype = type[i];
    int *jlist = firstneigh[i];
    int const jnum = numneigh[i];
    for (int jj = 0; jj < jnum; jj++) {
      int const j = jlist[jj] & NEIGHMASK;
      if (!(mask[j] & groupbit)) continue;
      auto itj = bj_tag_to_slot.find(tag[j]);
      if (itj == bj_tag_to_slot.end()) continue;
      int const sj = itj->second;
      if (sj / B != bi || sj == si) continue;
      int const jtype = type[j];
      double const delx = xi - x[j][0];
      double const dely = yi - x[j][1];
      double const delz = zi - x[j][2];
      double const rsq = delx * delx + dely * dely + delz * delz;
      if (rsq >= cutsq[itype][jtype]) continue;
      double const eta_j = etaflag ? atom->dvector[eta_index][j] : eta;
      double const etaij = eta_i * eta_j / std::sqrt(eta_i * eta_i + eta_j * eta_j);
      double const r = std::sqrt(rsq);
      double const rinv = 1.0 / r;
      double aij = rinv * ElectrodeMath::safe_erfc(g_ewald * r);
      aij -= ElectrodeMath::safe_erfc(etaij * r) * rinv;
      double *block = &bj_mat[static_cast<size_t>(bi) * B * B];
      block[(si % B) * B + (sj % B)] += aij;
      block[(sj % B) * B + (si % B)] += aij;
    }
  }

  double const selfint = 2.0 / MY_PIS * g_ewald;
  double const preta = MY_SQRT2 / MY_PIS;
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    auto it = bj_tag_to_slot.find(tag[i]);
    if (it == bj_tag_to_slot.end()) continue;
    int const s = it->second;
    double diag = preta * (etaflag ? atom->dvector[eta_index][i] : eta) - selfint;
    if (tfflag) diag += tf_types[type[i]];
    bj_mat[static_cast<size_t>(s / B) * B * B + (s % B) * B + (s % B)] += diag;
  }

  // ---- factorize blocks (with shift and diagonal fallback) ----
  bj_factor.assign(static_cast<size_t>(bj_nblocks) * B * B, 0.0);
  bj_mode.assign(bj_nblocks, -1);
  bj_shift.assign(bj_nblocks, 0.0);

  int n_plain = 0, n_shifted = 0, n_diag = 0;
  std::vector<double> L;
  for (int b = 0; b < bj_nblocks; b++) {
    int const n = bj_block_n[b];
    if (n <= 0) continue;
    double const *base = &bj_mat[static_cast<size_t>(b) * B * B];

    double scale = 1.0;
    double lower = 1e300;
    bool finite = true;
    for (int i = 0; i < n; i++) {
      double row = 0.0;
      for (int j = 0; j < n; j++) {
        if (j == i) continue;
        double const v = base[i * B + j];
        finite = finite && std::isfinite(v);
        row += std::fabs(v);
      }
      double const diag = base[i * B + i];
      finite = finite && std::isfinite(diag);
      scale = std::max(scale, std::fabs(diag));
      lower = std::min(lower, diag - row);
    }
    double const floorval = 1e-5 * scale;

    bool ok = false;
    double shift = 0.0;
    int mode = 0;
    for (int trial = 0; trial < 2 && finite && !ok; trial++) {
      if (trial == 1) {
        shift = std::max(0.0, floorval - lower) + floorval;
        mode = 1;
      }
      L.assign(static_cast<size_t>(B) * B, 0.0);
      for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) L[i * B + j] = base[i * B + j];
        L[i * B + i] += shift;
      }
      ok = block_jacobi_cholesky(L.data(), B, n, floorval);
    }
    if (!ok) {
      mode = 2;
      shift = 0.0;
      L.assign(static_cast<size_t>(B) * B, 0.0);
      for (int i = 0; i < n; i++) {
        double const d = base[i * B + i];
        L[i * B + i] = std::sqrt(std::isfinite(d) ? std::max(std::fabs(d), floorval) : scale);
      }
    }
    for (int i = n; i < B; i++) L[i * B + i] = 1.0;    // padded slots: identity

    std::copy(L.begin(), L.end(), bj_factor.begin() + static_cast<size_t>(b) * B * B);
    bj_mode[b] = mode;
    bj_shift[b] = shift;
    if (mode == 0) n_plain++;
    else if (mode == 1) n_shifted++;
    else n_diag++;
  }

  if (comm->me == 0 && (bj_nbuild == 0 || timer_flag)) {
    utils::logmesg(lmp,
                   "Block Jacobi: {} blocks of {} ({} plain, {} shifted, {} diagonal fallback), "
                   "build time {:.4g} s\n",
                   bj_nblocks, B, n_plain, n_shifted, n_diag, MPI_Wtime() - start);
  }
  bj_nbuild++;
}

/* ----------------------------------------------------------------------
   apply M^-1 to a local electrode vector (block forward/back substitution)
------------------------------------------------------------------------- */

std::vector<double> FixElectrodeConp::apply_block_jacobi(const std::vector<double> &v)
{
  assert((int) v.size() == nlocalele);
  int const B = bj_size;
  if (B <= 0 || bj_nblocks <= 0 || bj_factor.empty()) return v;

  std::vector<double> gath(static_cast<size_t>(bj_nblocks) * B, 0.0);
  for (int i = 0; i < nlocalele; i++) {
    int const s = bj_slot_local[i];
    if (s >= 0 && s < (int) gath.size()) gath[s] = v[i];
  }

  std::vector<double> rhs(B);
  for (int b = 0; b < bj_nblocks; b++) {
    int const n = bj_block_n[b];
    if (n <= 0) continue;
    double const *L = &bj_factor[static_cast<size_t>(b) * B * B];
    double *g = &gath[static_cast<size_t>(b) * B];
    for (int i = 0; i < n; i++) rhs[i] = g[i];
    for (int i = 0; i < n; i++) {
      double sum = rhs[i];
      for (int k = 0; k < i; k++) sum -= L[i * B + k] * rhs[k];
      rhs[i] = sum / L[i * B + i];
    }
    for (int i = n - 1; i >= 0; i--) {
      double sum = rhs[i];
      for (int k = i + 1; k < n; k++) sum -= L[k * B + i] * rhs[k];
      rhs[i] = sum / L[i * B + i];
    }
    for (int i = 0; i < n; i++) g[i] = rhs[i];
  }

  std::vector<double> z(nlocalele, 0.0);
  bool finite = true;
  for (int i = 0; i < nlocalele; i++) {
    int const s = bj_slot_local[i];
    double const zi = (s >= 0 && s < (int) gath.size()) ? gath[s] : v[i];
    finite = finite && std::isfinite(zi);
    z[i] = zi;
  }
  if (!finite) return v;    // safety: fall back to the identity preconditioner
  return z;
}


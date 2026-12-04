import logging
# removed for now, as oemof-logs will no longer be used for the time being
# from oemof.tools import logger
import os
from typing import Tuple
from threading import *
import pandas
from oemof import solph
from memory_profiler import memory_usage
from program_files.preprocessing import (create_energy_system,
                                         data_preparation,
                                         pareto_optimization)
from program_files.preprocessing.components import (
    district_heating, Bus, Source, Sink, Transformer, Storage, Link)
from program_files.preprocessing.create_graph import ESGraphRenderer
from program_files.postprocessing import create_results
from program_files.processing import optimize_model
from program_files.preprocessing.pre_model_analysis import \
    update_model_according_pre_model_results
from program_files.processing.optimize_model import constraint_optimization_against_two_values,constraint_optimization_of_criterion_adherence_to_a_minval, competition_constraint

def call_district_heating_creation(nodes_data: dict, nodes: list, busd: dict,
                                   district_heating_path: str,
                                   result_path: str, cluster_dh: bool
                                   ) -> Tuple[dict, list]:
    """
    
        :param nodes_data:
        :type nodes_data: dict
        :param nodes:
        :type nodes: list
        :param busd:
        :type busd: dict
        :param district_heating_path:
        :type district_heating_path: str
        :param result_path:
        :type result_path: str
        :param cluster_dh:
        :type cluster_dh: bool
        
        :return: - **nodes** (list) -
                 - **busd** (dict) -
    """
    # get the model definition's buses sheet content
    buses = nodes_data["buses"]
    # get only the active pipe types
    pipe_types = nodes_data["pipe types"].query("active == 1")

    # Detect both systems
    has_exergy = (
        len(buses[~buses["district heating conn. (exergy)"].isin(["0", 0])]) > 0
        and len(pipe_types.query("`anergy or exergy` == 'exergy'")) > 0
    )
    has_anergy = (
        len(buses[~buses["district heating conn. (anergy)"].isin(["0", 0])]) > 0
        and len(pipe_types.query("`anergy or exergy` == 'anergy'")) > 0
    )

    # If both systems exist
    if has_exergy and has_anergy:
        # Exergy
        nodes, busd = district_heating.district_heating(
                nodes_data=nodes_data,
                nodes=nodes, busd=busd,
                district_heating_path=district_heating_path,
                result_path=result_path,
                cluster_dh=cluster_dh,
                is_exergy=True
            )
        # Anergy
        nodes, busd = district_heating.district_heating(
                nodes_data=nodes_data,
                nodes=nodes,
                busd=busd,
                district_heating_path=district_heating_path,
                result_path=result_path,
                cluster_dh=cluster_dh,
                is_exergy=False
            )
    # check if at least one bus can possibly be connected to the
    # exergy heating net
    elif has_exergy:
        # creates the thermal network components as defined in
        # the model definition file and adds them to the list
        # of components (nodes)
        nodes, busd = district_heating.district_heating(
                nodes_data=nodes_data,
                nodes=nodes, busd=busd,
                district_heating_path=district_heating_path,
                result_path=result_path,
                cluster_dh=cluster_dh,
                is_exergy=True
            )
    elif has_anergy:
        # creates the thermal network components as defined in the
        # model definition file and adds them to the list of
        # components (nodes)
        nodes, busd = district_heating.district_heating(
                nodes_data=nodes_data,
                nodes=nodes,
                busd=busd,
                district_heating_path=district_heating_path,
                result_path=result_path,
                cluster_dh=cluster_dh,
                is_exergy=False
            )

    return busd, nodes

def build_energy_system(model_definition_file: str, result_path: str, num_threads: int,
               criterion_switch: bool, timeseries_prep: list,
               cluster_dh, district_heating_path=None, ):
    """
        Main function of the Spreadsheet System Model Generator

        :param model_definition_file: The model definition file must \
            contain the components specified above.
        :type model_definition_file: str ['xlsx']
        :param result_path: path of the folder where the results will \
            be saved
        :type result_path: str ['folder']
        :param num_threads: number of threads that the method may use
        :type num_threads: int
        :param criterion_switch: boolean which decides rather the \
            first and second optimization criterion will be switched \
            (True) or not (False)
        :type criterion_switch: bool
        :param xlsx_results: boolean which decides rather a flow \
            Spreadsheet will be created for each bus of the energy \
            system after the optimization (True) or not (False)
        :type xlsx_results: bool
        :param console_results: boolean which decides rather the \
            energy system's results will be printed in the console \
            (True) or not (False)
        :type console_results: bool
        :param timeseries_prep: list containing the attributes \
            necessary for timeseries simplifications
        :type timeseries_prep: list
        :param solver: str holding the user chosen solver
        :type solver: str
        :param cluster_dh: boolean which decides rather the district \
            heating components are clustered street wise (True) or not \
            (False)
        :type cluster_dh: bool
        :param graph: defines if the graph should be created
        :type graph: bool
        :param district_heating_path: path to the folder where already \
            calculated district heating data is stored
        :type district_heating_path: str['folder']
        :param lp_method: algorithm gurobi uses for solving the LP \
            (relaxation), see optimize_model.GUROBI_LP_METHODS
        :type lp_method: str
    """
    # sets number of threads for numpy
    os.environ['NUMEXPR_NUM_THREADS'] = str(num_threads)
    # imports data from the excel file and returns it as a dictionary
    nodes_data = create_energy_system.import_model_definition(
            filepath=model_definition_file)

    # Enforces a continuous time grid by interpolating missing gaps and averaging duplicate entries
    nodes_data = create_energy_system.align_timeseries_to_perfect_grid(nodes_data=nodes_data)
    
    # if the user has chosen two switch the optimization criteria the
    # nodes data dict is adapted
    if criterion_switch:
        pareto_optimization.change_optimization_criterion(
                nodes_data=nodes_data)
    
    # Timeseries Preprocessing
    variable_cost_factor, time_increment = data_preparation.timeseries_preparation(
            timeseries_prep_param=timeseries_prep,
            nodes_data=nodes_data,
            result_path=result_path)
    
    if timeseries_prep[0] != 'none':
        model_definition_file = result_path + "/modified_model_definition.xlsx"
    
    # created an energysystem as defined in the model definition file
    esys, nodes_data = create_energy_system.define_energy_system(
            nodes_data=nodes_data)
    
    # creates bus objects, excess sinks, and shortage sources as defined
    # in the model definition file buses sheet
    busd, nodes = Bus.buses(nd_buses=nodes_data["buses"], timeseries=nodes_data["timeseries"], nodes=[])
    
    busd, nodes = call_district_heating_creation(
        nodes_data=nodes_data,
        nodes=nodes,
        busd=busd,
        district_heating_path=district_heating_path,
        result_path=result_path,
        cluster_dh=cluster_dh
    )
    
    # PARALLEL CREATION OF ALL OBJECTS OF THE MODEL DEFINITION FILE
    
    # creates source objects as defined in the model definition file and
    # adds them to the list of components (nodes)
    thread1 = Thread(target=Source.Sources, args=(nodes_data, nodes, busd))
    thread1.start()
    # created sink objects as defined in the model definition file and
    # adds them to the list of components (nodes)
    thread2 = Thread(target=Sink.Sinks, args=(nodes_data, busd, nodes))
    thread2.start()
    # creates transformer objects as defined in the model definition
    # file and adds them to the list of components (nodes)
    thread3 = Thread(target=Transformer.Transformers,
                     args=(nodes_data, nodes, busd))
    thread3.start()
    # creates storage objects as defined in the model definition file
    # and adds them to the list of components (nodes)
    thread4 = Thread(target=Storage.Storages, args=(nodes_data, nodes, busd))
    thread4.start()
    # creates link objects as defined in the model definition file and
    # adds them to the list of components (nodes)
    thread5 = Thread(target=Link.Links, args=(nodes_data, nodes, busd))
    thread5.start()
    
    # wait until the threads have done their tasks
    thread1.join()
    thread2.join()
    thread3.join()
    thread4.join()
    thread5.join()
    
    # adds the created components to the energy system created in the
    # beginning of this method
    esys.add(*nodes)

    return esys, nodes_data, busd, variable_cost_factor, time_increment

def build_model(energy_system: solph.EnergySystem, 
                     nodes_data: dict, busd: dict) -> solph.Model:
    """
        Solves a given energy system for least costs and returns the
        optimized energy system.

        :param energy_system: energy system consisting a number of \
            components
        :type energy_system: oemof.solph.Energysystem
        :param num_threads: number of threads the solver is allowed to \
            use
        :type num_threads: int
        :param nodes_data: dictionary containing all components \
                           information out of the excel spreadsheet
        :type nodes_data: dict
        :param busd: dictionary containing the buses of the energysystem
        :type busd: dict
        :param solver: str holding the user chosen solver label
        :type solver: str
        :param lp_method: algorithm gurobi uses for solving the LP \
            (relaxation), one of the keys of GUROBI_LP_METHODS; \
            ignored for other solvers
        :type lp_method: str

        :return: - **om** (oemof.solph.Model) - solved oemof model
    """
    import logging

    # add nodes and flows to energy system
    logging.info("\t " + 56 * "*")
    logging.info("\t Create Energy System...")
    
    # creation of a least cost model from the energy system
    om = solph.Model(energy_system)
    column_label = "constraint cost limit"
    if str(next(nodes_data["energysystem"].iterrows())[1][column_label]) \
            not in ["none", "None"]:
        limit = float(
            next(nodes_data["energysystem"].iterrows())[1][column_label]
        )
        if len(nodes_data["storages"].loc[
                   nodes_data["storages"]["active"] == 1]) > 0:
            om = constraint_optimization_against_two_values(om=om,
                                                            limit=limit,
                                                            storages=True)

        else:
            om = constraint_optimization_against_two_values(om=om,
                                                            limit=limit)
    column_label = "minimum final energy reduction"
    if str(next(nodes_data["energysystem"].iterrows())[1][column_label]) \
            not in ["none", "None"]:
        limit = float(
            next(nodes_data["energysystem"].iterrows())[1][column_label]
        )
        om = constraint_optimization_of_criterion_adherence_to_a_minval(
            om=om, limit=limit)

    # limit for two given outflows e.g area_competition
    if "competition constraints" in nodes_data:
        om = competition_constraint(
            om=om,
            comp_constraints=nodes_data["competition constraints"],
            energy_system=energy_system)

    for num, row in nodes_data["links"].iterrows():
        for comp, outflow in om.flows.keys():
            # searching for the output-flows of the link labeled
            # z['label']
            if isinstance(comp, solph.components.Link) \
                    and str(comp) == row["label"]:
                # check if the link is undirected and ensure that the
                # solver has to invest the same amount on both
                # directions
                if row["(un)directed"] == "undirected":
                    comp = energy_system.groups[row["label"]]
                    solph.constraints.equate_variables(
                        model=om,
                        var1=om.InvestmentFlowBlock.invest[
                            comp, busd[row["bus1"]]],
                        var2=om.InvestmentFlowBlock.invest[
                            comp, busd[row["bus2"]]],
                    )
    return om



def solve_model(om, solver, num_threads, logfile_path = None , lp_method ="automatic"):
    logging.info("\t " + 56 * "*")
    logging.info("\t " + "Starting Optimization with " + solver + "-Solver")

    GUROBI_LP_METHODS = {"automatic": -1,
                     "primal simplex": 0,
                     "dual simplex": 1,
                     "barrier": 2,
                     "concurrent": 3,
                     "deterministic concurrent": 4}
    
    # solving the linear problem using the given solver
    if solver == 'gurobi':
        om.solve(solver=solver,
                 cmdline_options={"threads": num_threads,
                                  "method": GUROBI_LP_METHODS[lp_method],
                                  "LogFile": logfile_path})
    else:
        om.solve(solver=solver)
    logging.info("\t Memory Usage during processing: "
                 + str(memory_usage()[0]))
    return om
import sqlite3
import pytest
from data.empirical.allen_synphys import aggregate_database as a


def fixture(realistic=False):
    db=sqlite3.connect(":memory:")
    for table,columns in a.TABLES.items():
        db.execute(f"CREATE TABLE {table} ("+",".join(c+" INTEGER PRIMARY KEY" if realistic and c=="id" else c for c in sorted(columns))+(",age" if table=="slice" else ",unapproved_payload" if realistic and table=="pair" else "")+")")
    if realistic:
        db.execute("CREATE INDEX private_pair_index ON pair(unapproved_payload)")
    db.execute("INSERT INTO slice(id,species,age) VALUES(1,'human',99),(2,'mouse',77)")
    db.execute("INSERT INTO experiment(id,slice_id) VALUES(1,1),(2,2)")
    db.execute("INSERT INTO pair(id,experiment_id,has_synapse,has_electrical,n_ex_test_spikes,n_in_test_spikes) VALUES(1,1,1,0,10,0),(2,2,NULL,0,0,0),(3,1,0,0,10,0)")
    db.execute("INSERT INTO synapse(pair_id,synapse_type,latency,psp_amplitude) VALUES(1,'ex',.002,.0002)")
    db.execute("INSERT INTO dynamics(pair_id,qc_pass,n_source_events,paired_pulse_ratio_50hz) VALUES(1,1,20,.5)")
    db.commit()
    return db


def test_aggregate_species_status_and_no_private_columns():
    with fixture() as db:
        result=a.aggregate(db,a.schema_check(db))
        assert result["all_pair_records"]==3
        human=result["species"]["human"];mouse=result["species"]["mouse"]
        assert human["manual_chemical_calls"]["positive"]==1 and human["manual_chemical_calls"]["negative"]==1
        assert mouse["manual_chemical_calls"]["missing"]==1
        assert human["synaptic_metrics"]["ex"]["latency"]["valid"]==1
        assert human["synaptic_metrics"]["ex"]["latency"]["median"] is None
        assert human["dynamics_qc_pass"]==1
        with pytest.raises(sqlite3.DatabaseError):
            db.execute("SELECT age FROM slice")


def test_metric_missing_invalid_and_small_sample():
    r=a.metric_summary([1.,2.,3.,4.,5.,None,float("inf"),-1],positive=True)
    assert r["valid"]==5 and r["median"]==3 and r["missing"]==1 and r["invalid"]==2


def test_grouped_pair_inventory_not_limited_by_row_materialization(monkeypatch):
    monkeypatch.setattr(a,"MAX_ROWS",2)
    with fixture() as db:
        result=a.aggregate(db,a.schema_check(db))
        assert result["all_pair_records"]==3
        assert result["species"]["human"]["exc_test_spike_coverage"]["positive"]==2


def test_integer_primary_key_and_unapproved_index():
    with fixture(realistic=True) as db:
        db.execute("INSERT INTO pair(id,experiment_id) VALUES(4,NULL)")
        db.commit()  # setup transaction must end before installing the read-only authorizer
        result=a.aggregate(db,a.schema_check(db))
        assert result["all_pair_records"]==4
        assert result["pair_records_outside_human_mouse_join"]==1
        with pytest.raises(sqlite3.DatabaseError):
            db.execute("SELECT unapproved_payload FROM pair")

"""
Database models and CRUD helpers using SQLAlchemy + SQLite.
All queries are scoped by user_id for data isolation.
"""

import datetime
from sqlalchemy import (
    create_engine, Column, Integer, String, Float, Boolean, Text,
    DateTime, Date, ForeignKey, UniqueConstraint,
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
import bcrypt

from config import DB_PATH

Base = declarative_base()
engine = create_engine(DB_PATH, echo=False, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)


# ──────────────────────────────────────────────
# ORM Models
# ──────────────────────────────────────────────

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String, unique=True, nullable=False)
    password_hash = Column(String, nullable=False)
    name = Column(String)
    email = Column(String)
    phone = Column(String)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    vehicles = relationship("Vehicle", back_populates="user", cascade="all, delete-orphan")


class Vehicle(Base):
    __tablename__ = "vehicles"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    vehicle_id_display = Column(String, nullable=False)
    model = Column(String)
    manufacturing_year = Column(Integer)
    engine_type = Column(String)
    mileage = Column(Float)
    last_service_date = Column(Date)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    user = relationship("User", back_populates="vehicles")
    uploads = relationship("SensorUpload", back_populates="vehicle", cascade="all, delete-orphan")
    readings = relationship("SensorReading", back_populates="vehicle", cascade="all, delete-orphan")
    maintenance_records = relationship("MaintenanceHistory", back_populates="vehicle", cascade="all, delete-orphan")
    alerts = relationship("Alert", back_populates="vehicle", cascade="all, delete-orphan")
    predictions = relationship("Prediction", back_populates="vehicle", cascade="all, delete-orphan")

    __table_args__ = (UniqueConstraint("user_id", "vehicle_id_display"),)


class SensorUpload(Base):
    __tablename__ = "sensor_uploads"

    id = Column(Integer, primary_key=True, autoincrement=True)
    vehicle_id = Column(Integer, ForeignKey("vehicles.id"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    filename = Column(String)
    row_count_raw = Column(Integer)
    row_count_clean = Column(Integer)
    upload_time = Column(DateTime, default=datetime.datetime.utcnow)
    preprocessing_log = Column(Text)  # JSON string

    vehicle = relationship("Vehicle", back_populates="uploads")
    readings = relationship("SensorReading", back_populates="upload", cascade="all, delete-orphan")


class SensorReading(Base):
    __tablename__ = "sensor_readings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    upload_id = Column(Integer, ForeignKey("sensor_uploads.id"), nullable=False)
    vehicle_id = Column(Integer, ForeignKey("vehicles.id"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    timestamp = Column(DateTime)
    engine_temp = Column(Float)
    oil_pressure = Column(Float)
    coolant_temp = Column(Float)
    engine_rpm = Column(Float)
    vibration = Column(Float)
    fuel_consumption = Column(Float)
    battery_voltage = Column(Float)
    tire_pressure = Column(Float)
    speed = Column(Float)
    engine_load = Column(Float)
    failure_label = Column(Integer)  # 0 or 1

    upload = relationship("SensorUpload", back_populates="readings")
    vehicle = relationship("Vehicle", back_populates="readings")


class TrainedModel(Base):
    __tablename__ = "trained_models"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    vehicle_id = Column(Integer, nullable=True)
    model_name = Column(String, nullable=False)
    model_path = Column(String, nullable=False)
    scaler_path = Column(String)
    accuracy = Column(Float)
    precision_score = Column(Float)
    recall = Column(Float)
    f1 = Column(Float)
    roc_auc = Column(Float)
    is_best = Column(Boolean, default=False)
    trained_at = Column(DateTime, default=datetime.datetime.utcnow)


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    vehicle_id = Column(Integer, ForeignKey("vehicles.id"), nullable=False)
    model_id = Column(Integer, ForeignKey("trained_models.id"), nullable=True)
    prediction = Column(String)
    failure_prob = Column(Float)
    health_score = Column(Float)
    top_features = Column(Text)  # JSON
    predicted_at = Column(DateTime, default=datetime.datetime.utcnow)

    vehicle = relationship("Vehicle", back_populates="predictions")


class MaintenanceHistory(Base):
    __tablename__ = "maintenance_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    vehicle_id = Column(Integer, ForeignKey("vehicles.id"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    service_date = Column(Date, nullable=False)
    service_type = Column(String, nullable=False)
    parts_replaced = Column(String)
    cost = Column(Float)
    notes = Column(Text)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    vehicle = relationship("Vehicle", back_populates="maintenance_records")


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    vehicle_id = Column(Integer, ForeignKey("vehicles.id"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    alert_type = Column(String, nullable=False)
    severity = Column(String, nullable=False)
    message = Column(String, nullable=False)
    is_dismissed = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    vehicle = relationship("Vehicle", back_populates="alerts")


# ──────────────────────────────────────────────
# Database initialization
# ──────────────────────────────────────────────

def init_db():
    """Create all tables if they don't exist."""
    Base.metadata.create_all(engine)


def get_session():
    """Get a new database session."""
    return SessionLocal()


# ──────────────────────────────────────────────
# User CRUD
# ──────────────────────────────────────────────

def hash_password(password: str) -> str:
    """Hash a password with bcrypt."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, hashed: str) -> bool:
    """Verify a password against its bcrypt hash."""
    return bcrypt.checkpw(password.encode("utf-8"), hashed.encode("utf-8"))


def create_user(username: str, password: str, name: str = None,
                email: str = None, phone: str = None) -> User | None:
    """Create a new user. Returns None if username already exists."""
    session = get_session()
    try:
        existing = session.query(User).filter_by(username=username).first()
        if existing:
            return None
        user = User(
            username=username,
            password_hash=hash_password(password),
            name=name,
            email=email,
            phone=phone,
        )
        session.add(user)
        session.commit()
        session.refresh(user)
        return user
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def authenticate_user(username: str, password: str) -> User | None:
    """Authenticate user by username and password. Returns User or None."""
    session = get_session()
    try:
        user = session.query(User).filter_by(username=username).first()
        if user and verify_password(password, user.password_hash):
            return user
        return None
    finally:
        session.close()


def get_user_by_id(user_id: int) -> User | None:
    """Get user by ID."""
    session = get_session()
    try:
        return session.query(User).filter_by(id=user_id).first()
    finally:
        session.close()


# ──────────────────────────────────────────────
# Vehicle CRUD
# ──────────────────────────────────────────────

def create_vehicle(user_id: int, vehicle_id_display: str, model: str = None,
                   manufacturing_year: int = None, engine_type: str = None,
                   mileage: float = None, last_service_date=None) -> Vehicle | None:
    """Create a vehicle for a user. Returns None if vehicle_id_display already exists for that user."""
    session = get_session()
    try:
        existing = session.query(Vehicle).filter_by(
            user_id=user_id, vehicle_id_display=vehicle_id_display
        ).first()
        if existing:
            return None
        vehicle = Vehicle(
            user_id=user_id,
            vehicle_id_display=vehicle_id_display,
            model=model,
            manufacturing_year=manufacturing_year,
            engine_type=engine_type,
            mileage=mileage,
            last_service_date=last_service_date,
        )
        session.add(vehicle)
        session.commit()
        session.refresh(vehicle)
        return vehicle
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_vehicles_for_user(user_id: int) -> list[Vehicle]:
    """Get all vehicles for a user."""
    session = get_session()
    try:
        return session.query(Vehicle).filter_by(user_id=user_id).order_by(Vehicle.created_at.desc()).all()
    finally:
        session.close()


def get_vehicle_by_id(vehicle_id: int, user_id: int) -> Vehicle | None:
    """Get a specific vehicle, scoped by user."""
    session = get_session()
    try:
        return session.query(Vehicle).filter_by(id=vehicle_id, user_id=user_id).first()
    finally:
        session.close()


# ──────────────────────────────────────────────
# Sensor Upload CRUD
# ──────────────────────────────────────────────

def create_sensor_upload(vehicle_id: int, user_id: int, filename: str,
                         row_count_raw: int, row_count_clean: int,
                         preprocessing_log: str) -> SensorUpload:
    """Create a sensor upload record."""
    session = get_session()
    try:
        upload = SensorUpload(
            vehicle_id=vehicle_id,
            user_id=user_id,
            filename=filename,
            row_count_raw=row_count_raw,
            row_count_clean=row_count_clean,
            preprocessing_log=preprocessing_log,
        )
        session.add(upload)
        session.commit()
        session.refresh(upload)
        return upload
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def save_sensor_readings(upload_id: int, vehicle_id: int, user_id: int,
                         df) -> int:
    """Bulk-insert sensor readings from a DataFrame. Returns number of rows inserted."""
    import pandas as pd
    from config import SENSOR_COLUMNS

    session = get_session()
    try:
        records = []
        for _, row in df.iterrows():
            reading = SensorReading(
                upload_id=upload_id,
                vehicle_id=vehicle_id,
                user_id=user_id,
                timestamp=pd.to_datetime(row.get("timestamp")) if pd.notna(row.get("timestamp")) else None,
                engine_temp=row.get("engine_temp"),
                oil_pressure=row.get("oil_pressure"),
                coolant_temp=row.get("coolant_temp"),
                engine_rpm=row.get("engine_rpm"),
                vibration=row.get("vibration"),
                fuel_consumption=row.get("fuel_consumption"),
                battery_voltage=row.get("battery_voltage"),
                tire_pressure=row.get("tire_pressure"),
                speed=row.get("speed"),
                engine_load=row.get("engine_load"),
                failure_label=int(row.get("failure_label", 0)) if pd.notna(row.get("failure_label")) else 0,
            )
            records.append(reading)
        session.bulk_save_objects(records)
        session.commit()
        return len(records)
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_sensor_readings(vehicle_id: int, user_id: int, upload_id: int = None):
    """Get sensor readings as a list of dicts. Optionally filter by upload."""
    import pandas as pd

    session = get_session()
    try:
        query = session.query(SensorReading).filter_by(
            vehicle_id=vehicle_id, user_id=user_id
        )
        if upload_id:
            query = query.filter_by(upload_id=upload_id)
        query = query.order_by(SensorReading.timestamp.asc())
        readings = query.all()

        if not readings:
            return pd.DataFrame()

        data = []
        for r in readings:
            data.append({
                "id": r.id,
                "timestamp": r.timestamp,
                "engine_temp": r.engine_temp,
                "oil_pressure": r.oil_pressure,
                "coolant_temp": r.coolant_temp,
                "engine_rpm": r.engine_rpm,
                "vibration": r.vibration,
                "fuel_consumption": r.fuel_consumption,
                "battery_voltage": r.battery_voltage,
                "tire_pressure": r.tire_pressure,
                "speed": r.speed,
                "engine_load": r.engine_load,
                "failure_label": r.failure_label,
            })
        return pd.DataFrame(data)
    finally:
        session.close()


def get_uploads_for_vehicle(vehicle_id: int, user_id: int) -> list[SensorUpload]:
    """Get all uploads for a vehicle."""
    session = get_session()
    try:
        return session.query(SensorUpload).filter_by(
            vehicle_id=vehicle_id, user_id=user_id
        ).order_by(SensorUpload.upload_time.desc()).all()
    finally:
        session.close()


# ──────────────────────────────────────────────
# Trained Model CRUD
# ──────────────────────────────────────────────

def save_trained_model(user_id: int, vehicle_id: int, model_name: str,
                       model_path: str, scaler_path: str, metrics: dict,
                       is_best: bool = False) -> TrainedModel:
    """Save trained model metadata."""
    session = get_session()
    try:
        tm = TrainedModel(
            user_id=user_id,
            vehicle_id=vehicle_id,
            model_name=model_name,
            model_path=model_path,
            scaler_path=scaler_path,
            accuracy=metrics.get("accuracy"),
            precision_score=metrics.get("precision"),
            recall=metrics.get("recall"),
            f1=metrics.get("f1"),
            roc_auc=metrics.get("roc_auc"),
            is_best=is_best,
        )
        session.add(tm)
        session.commit()
        session.refresh(tm)
        return tm
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_best_model(user_id: int, vehicle_id: int = None) -> TrainedModel | None:
    """Get the current best model for a user (optionally per vehicle)."""
    session = get_session()
    try:
        query = session.query(TrainedModel).filter_by(user_id=user_id, is_best=True)
        if vehicle_id:
            query = query.filter_by(vehicle_id=vehicle_id)
        return query.order_by(TrainedModel.trained_at.desc()).first()
    finally:
        session.close()


def get_all_trained_models(user_id: int) -> list[TrainedModel]:
    """Get all trained models for a user."""
    session = get_session()
    try:
        return session.query(TrainedModel).filter_by(
            user_id=user_id
        ).order_by(TrainedModel.trained_at.desc()).all()
    finally:
        session.close()


def clear_best_model_flags(user_id: int):
    """Clear all best-model flags for a user before setting a new one."""
    session = get_session()
    try:
        session.query(TrainedModel).filter_by(
            user_id=user_id, is_best=True
        ).update({"is_best": False})
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# ──────────────────────────────────────────────
# Prediction CRUD
# ──────────────────────────────────────────────

def save_prediction(user_id: int, vehicle_id: int, model_id: int,
                    prediction: str, failure_prob: float,
                    health_score: float, top_features: str) -> Prediction:
    """Save a prediction result."""
    session = get_session()
    try:
        pred = Prediction(
            user_id=user_id,
            vehicle_id=vehicle_id,
            model_id=model_id,
            prediction=prediction,
            failure_prob=failure_prob,
            health_score=health_score,
            top_features=top_features,
        )
        session.add(pred)
        session.commit()
        session.refresh(pred)
        return pred
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_predictions_for_vehicle(vehicle_id: int, user_id: int) -> list[Prediction]:
    """Get all predictions for a vehicle."""
    session = get_session()
    try:
        return session.query(Prediction).filter_by(
            vehicle_id=vehicle_id, user_id=user_id
        ).order_by(Prediction.predicted_at.desc()).all()
    finally:
        session.close()


def get_latest_prediction(vehicle_id: int, user_id: int) -> Prediction | None:
    """Get the most recent prediction for a vehicle."""
    session = get_session()
    try:
        return session.query(Prediction).filter_by(
            vehicle_id=vehicle_id, user_id=user_id
        ).order_by(Prediction.predicted_at.desc()).first()
    finally:
        session.close()


# ──────────────────────────────────────────────
# Maintenance History CRUD
# ──────────────────────────────────────────────

def create_maintenance_record(vehicle_id: int, user_id: int, service_date,
                              service_type: str, parts_replaced: str = None,
                              cost: float = None, notes: str = None) -> MaintenanceHistory:
    """Create a maintenance history record."""
    session = get_session()
    try:
        record = MaintenanceHistory(
            vehicle_id=vehicle_id,
            user_id=user_id,
            service_date=service_date,
            service_type=service_type,
            parts_replaced=parts_replaced,
            cost=cost,
            notes=notes,
        )
        session.add(record)
        session.commit()
        session.refresh(record)
        return record
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_maintenance_history(vehicle_id: int, user_id: int) -> list[MaintenanceHistory]:
    """Get maintenance history for a vehicle."""
    session = get_session()
    try:
        return session.query(MaintenanceHistory).filter_by(
            vehicle_id=vehicle_id, user_id=user_id
        ).order_by(MaintenanceHistory.service_date.desc()).all()
    finally:
        session.close()


def update_maintenance_record(record_id: int, user_id: int, **kwargs) -> bool:
    """Update a maintenance record. Returns True if updated."""
    session = get_session()
    try:
        record = session.query(MaintenanceHistory).filter_by(
            id=record_id, user_id=user_id
        ).first()
        if not record:
            return False
        for key, value in kwargs.items():
            if hasattr(record, key):
                setattr(record, key, value)
        session.commit()
        return True
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def delete_maintenance_record(record_id: int, user_id: int) -> bool:
    """Delete a maintenance record. Returns True if deleted."""
    session = get_session()
    try:
        record = session.query(MaintenanceHistory).filter_by(
            id=record_id, user_id=user_id
        ).first()
        if not record:
            return False
        session.delete(record)
        session.commit()
        return True
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# ──────────────────────────────────────────────
# Alert CRUD
# ──────────────────────────────────────────────

def create_alert(vehicle_id: int, user_id: int, alert_type: str,
                 severity: str, message: str) -> Alert:
    """Create an alert."""
    session = get_session()
    try:
        alert = Alert(
            vehicle_id=vehicle_id,
            user_id=user_id,
            alert_type=alert_type,
            severity=severity,
            message=message,
        )
        session.add(alert)
        session.commit()
        session.refresh(alert)
        return alert
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_active_alerts(user_id: int, vehicle_id: int = None) -> list[Alert]:
    """Get non-dismissed alerts for a user."""
    session = get_session()
    try:
        query = session.query(Alert).filter_by(user_id=user_id, is_dismissed=False)
        if vehicle_id:
            query = query.filter_by(vehicle_id=vehicle_id)
        return query.order_by(Alert.created_at.desc()).all()
    finally:
        session.close()


def get_all_alerts(user_id: int, vehicle_id: int = None) -> list[Alert]:
    """Get all alerts (including dismissed) for a user."""
    session = get_session()
    try:
        query = session.query(Alert).filter_by(user_id=user_id)
        if vehicle_id:
            query = query.filter_by(vehicle_id=vehicle_id)
        return query.order_by(Alert.created_at.desc()).all()
    finally:
        session.close()


def dismiss_alert(alert_id: int, user_id: int) -> bool:
    """Dismiss an alert. Returns True if dismissed."""
    session = get_session()
    try:
        alert = session.query(Alert).filter_by(id=alert_id, user_id=user_id).first()
        if not alert:
            return False
        alert.is_dismissed = True
        session.commit()
        return True
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_all_predictions_for_user(user_id: int) -> list[Prediction]:
    """Get all predictions across all vehicles for a user."""
    session = get_session()
    try:
        return session.query(Prediction).filter_by(
            user_id=user_id
        ).order_by(Prediction.predicted_at.desc()).all()
    finally:
        session.close()

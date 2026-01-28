from sqlalchemy import create_engine, Column, Integer, String, Boolean, ForeignKey
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

Base = declarative_base()

class Student(Base):
    __tablename__ = 'students'
    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)
    roll_number = Column(String, unique=True, nullable=False)
    degree = Column(String, nullable=True) # Added: Degree (B.Tech/M.Tech)
    stream = Column(String, nullable=True) # Added: Stream
    bench_id = Column(Integer, ForeignKey('benches.id'), nullable=True)
    is_registered = Column(Boolean, default=False)
    
    bench = relationship("Bench", back_populates="student")
    logs = relationship("MalpracticeLog", back_populates="student")

class Bench(Base):
    __tablename__ = 'benches'
    id = Column(Integer, primary_key=True)
    room_number = Column(String, nullable=True)
    row_number = Column(Integer, nullable=False)
    bench_number = Column(Integer, nullable=False)
    seat_number = Column(Integer, nullable=False)
    
    student = relationship("Student", uselist=False, back_populates="bench")

class MalpracticeLog(Base):
    __tablename__ = 'malpractice_logs'
    id = Column(Integer, primary_key=True)
    student_id = Column(Integer, ForeignKey('students.id'), nullable=True)
    timestamp = Column(String, nullable=False)
    incident_type = Column(String, nullable=False) # e.g., "Phone", "Head Turn"
    description = Column(String, nullable=True)
    
    student = relationship("Student", back_populates="logs")

# Setup DB - Using v5 for final release schema
engine = create_engine('sqlite:///exam_system_v5.db')
Base.metadata.create_all(engine)
Session = sessionmaker(bind=engine)

def get_db_session():
    return Session()

def setup_room_layout(room_no, rows, benches_per_row, seats_per_bench):
    session = Session()
    try:
        # 1. Clear existing layout for THIS room only
        
        # Determine benches currently in this room
        existing_benches = session.query(Bench).filter_by(room_number=room_no).all()
        existing_bench_ids = [b.id for b in existing_benches]
        
        if existing_bench_ids:
            # Unassign any students currently assigned to these benches
            session.query(Student).filter(Student.bench_id.in_(existing_bench_ids)).update({Student.bench_id: None}, synchronize_session=False)
            
            # Delete the benches
            session.query(Bench).filter(Bench.room_number == room_no).delete(synchronize_session=False)
            session.commit()

        # 2. Generate new benches for this room
        for r in range(1, rows + 1):
            for b in range(1, benches_per_row + 1):
                for s in range(1, seats_per_bench + 1):
                    bench_slot = Bench(
                        room_number=room_no,
                        row_number=r,
                        bench_number=b,
                        seat_number=s
                    )
                    session.add(bench_slot)
        
        session.commit()
        print(f"Room {room_no} layout created: {rows}x{benches_per_row}x{seats_per_bench}")
        
    except Exception as e:
        session.rollback()
        print(f"Error setting up room: {e}")
    finally:
        session.close()

# Keep init_db for backward compatibility or initial setup if needed, 
# but simply redirect it for now or deprecate.
def init_db(room_no, rows, benches_per_row, seats_per_bench, reset=False):
    if reset:
         # Global reset if absolutely requested
         session = Session()
         session.query(Student).update({Student.bench_id: None})
         session.query(Bench).delete()
         session.commit()
         session.close()
    
    setup_room_layout(room_no, rows, benches_per_row, seats_per_bench)

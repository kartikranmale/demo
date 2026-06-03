"""
Database Migration Script
Creates all new tables for dynamic learning system
Works with both SQLite and MySQL
"""
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import inspect, text
from api.database import engine, SessionLocal, Base
from api.dynamic_learning import (
    UserFeedback, 
    DynamicLabel, 
    SenderReputation, 
    EmailPattern
)

def check_table_exists(table_name: str) -> bool:
    """Check if table exists in database"""
    inspector = inspect(engine)
    return table_name in inspector.get_table_names()

def drop_table_if_exists(table_name: str):
    """Drop table if it exists (for fresh migration)"""
    if check_table_exists(table_name):
        print(f"   ⚠️  Table '{table_name}' already exists - dropping...")
        with engine.connect() as conn:
            conn.execute(text(f"DROP TABLE {table_name}"))
            conn.commit()
        print(f"   ✅ Table '{table_name}' dropped")

def migrate_database(fresh: bool = False):
    """
    Migrate database to include new learning tables
    
    Args:
        fresh: If True, drops existing tables and recreates (use with caution!)
    """
    
    print("=" * 80)
    print("🗄️  Database Migration - Dynamic Learning System")
    print("=" * 80)
    
    # Check database connection
    print("\n🔌 Checking database connection...")
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("   ✅ Database connection successful")
        print(f"   📍 Database URL: {engine.url}")
    except Exception as e:
        print(f"   ❌ Database connection failed: {e}")
        print("\n💡 Check your .env file and DATABASE_URL setting")
        return False
    
    # List of new tables to create
    new_tables = {
        'user_feedback_learning': UserFeedback,
        'dynamic_labels': DynamicLabel,
        'sender_reputation': SenderReputation,
        'email_patterns': EmailPattern
    }
    
    print(f"\n📊 Migration mode: {'FRESH (drop existing)' if fresh else 'SAFE (keep existing)'}")
    
    # Check existing tables
    print("\n🔍 Checking existing tables...")
    inspector = inspect(engine)
    existing_tables = inspector.get_table_names()
    
    print(f"   Found {len(existing_tables)} existing tables:")
    for table in existing_tables:
        print(f"      • {table}")
    
    # Handle fresh migration
    if fresh:
        print("\n⚠️  FRESH MIGRATION - This will delete existing data!")
        confirm = input("   Are you sure? Type 'yes' to continue: ")
        
        if confirm.lower() != 'yes':
            print("   ❌ Migration cancelled")
            return False
        
        print("\n🗑️  Dropping existing learning tables...")
        for table_name in new_tables.keys():
            try:
                drop_table_if_exists(table_name)
            except Exception as e:
                print(f"   ⚠️  Could not drop {table_name}: {e}")
    
    # Create new tables
    print("\n🔨 Creating new tables...")
    
    created_tables = []
    skipped_tables = []
    
    for table_name, model_class in new_tables.items():
        try:
            if check_table_exists(table_name) and not fresh:
                print(f"   ⏭️  Table '{table_name}' already exists - skipping")
                skipped_tables.append(table_name)
            else:
                # Create individual table
                model_class.__table__.create(engine, checkfirst=True)
                print(f"   ✅ Created table: {table_name}")
                created_tables.append(table_name)
        except Exception as e:
            print(f"   ❌ Error creating {table_name}: {e}")
            print(f"      Trying to create anyway...")
            try:
                model_class.metadata.create_all(engine)
                print(f"   ✅ Created table: {table_name} (second attempt)")
                created_tables.append(table_name)
            except Exception as e2:
                print(f"   ❌ Failed again: {e2}")
    
    # Verify tables were created
    print("\n✅ Verifying created tables...")
    inspector = inspect(engine)
    current_tables = inspector.get_table_names()
    
    for table_name in new_tables.keys():
        if table_name in current_tables:
            # Get column info
            columns = inspector.get_columns(table_name)
            print(f"\n   ✅ Table: {table_name}")
            print(f"      Columns: {len(columns)}")
            for col in columns:
                print(f"         • {col['name']} ({col['type']})")
        else:
            print(f"\n   ❌ Table NOT found: {table_name}")
    
    # Test database access
    print("\n🧪 Testing database access...")
    db = SessionLocal()
    try:
        # Test queries
        feedback_count = db.query(UserFeedback).count()
        labels_count = db.query(DynamicLabel).count()
        senders_count = db.query(SenderReputation).count()
        patterns_count = db.query(EmailPattern).count()
        
        print(f"   ✅ UserFeedback: {feedback_count} records")
        print(f"   ✅ DynamicLabel: {labels_count} records")
        print(f"   ✅ SenderReputation: {senders_count} records")
        print(f"   ✅ EmailPattern: {patterns_count} records")
        
        print("\n   ✅ All tables accessible!")
        
    except Exception as e:
        print(f"\n   ❌ Error accessing tables: {e}")
        print("\n   💡 Try running with --fresh flag to recreate tables")
        db.close()
        return False
    finally:
        db.close()
    
    # Summary
    print("\n" + "=" * 80)
    print("📋 Migration Summary")
    print("=" * 80)
    
    if created_tables:
        print(f"\n✅ Created {len(created_tables)} new tables:")
        for table in created_tables:
            print(f"   • {table}")
    
    if skipped_tables:
        print(f"\n⏭️  Skipped {len(skipped_tables)} existing tables:")
        for table in skipped_tables:
            print(f"   • {table}")
    
    print("\n🎉 Migration complete!")
    print("\n📝 Next steps:")
    print("   1. Start/restart your server")
    print("   2. Use the system and provide feedback")
    print("   3. Run retraining after collecting feedback")
    
    return True

def show_table_info():
    """Show information about existing tables"""
    print("\n📊 Database Table Information")
    print("=" * 80)
    
    inspector = inspect(engine)
    tables = inspector.get_table_names()
    
    if not tables:
        print("   ℹ️  No tables found in database")
        return
    
    for table in tables:
        print(f"\n📋 Table: {table}")
        
        # Get columns
        columns = inspector.get_columns(table)
        print(f"   Columns ({len(columns)}):")
        for col in columns:
            nullable = "NULL" if col['nullable'] else "NOT NULL"
            default = f" DEFAULT {col['default']}" if col.get('default') else ""
            print(f"      • {col['name']}: {col['type']} {nullable}{default}")
        
        # Get row count
        try:
            with engine.connect() as conn:
                result = conn.execute(text(f"SELECT COUNT(*) FROM {table}"))
                count = result.scalar()
                print(f"   Records: {count}")
        except:
            print(f"   Records: Unable to query")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Migrate database for dynamic learning")
    parser.add_argument(
        '--fresh',
        action='store_true',
        help='Drop existing tables and recreate (WARNING: deletes data!)'
    )
    parser.add_argument(
        '--info',
        action='store_true',
        help='Show information about existing tables'
    )
    
    args = parser.parse_args()
    
    if args.info:
        show_table_info()
    else:
        success = migrate_database(fresh=args.fresh)
        sys.exit(0 if success else 1)